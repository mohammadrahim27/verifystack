//! Deadline scheduler for several AI jobs that share one accelerator.
//!
//! The accelerator runs one model at a time and a running model cannot be
//! interrupted. So the decision that matters is made *before* starting a job:
//! "if I start this now, will a critical job still finish on time?"
//!
//! Rules:
//!   * A normal job only starts if every critical job, including frames that
//!     have not arrived yet, still meets its deadline afterwards. If the best
//!     version of the model does not fit, lighter versions are tried. If none
//!     fits, the job waits.
//!   * Critical jobs run earliest-deadline-first and use the best version that
//!     keeps all critical jobs on time.
//!   * Only the newest frame of each job is kept. Old frames are useless.
//!   * Costs are measured while running, so the scheduler follows the chip as it
//!     heats up or slows down.
//!
//! What is and is not guaranteed: if no run takes longer than its estimate, a
//! normal job never makes a critical job late. Estimates come from recent runs,
//! so a run slower than anything seen lately can still cause a miss. The margin
//! makes that rarer at the price of less time for normal jobs.
//!
//! No threads, no clock, no I/O: the caller passes the time in. The same code
//! therefore runs on any chip, and in tests with a simulated clock.

use std::collections::VecDeque;

pub type Ns = i64;

const WINDOW: usize = 64;
/// Measurements older than this are forgotten. Without it, one slow spike could
/// make a version look too expensive to ever be tried (and measured) again.
const MAX_AGE_NS: Ns = 5_000_000_000;
/// Give up proving safety after this many simulated critical jobs.
const MAX_SIM_JOBS: usize = 512;

struct Variant {
    initial: Ns,
    samples: VecDeque<(Ns, Ns)>, // (when, cost)
}

impl Variant {
    /// A high (about p98) recent cost: the second largest of a full window,
    /// the largest of a small one.
    fn estimate(&self, now: Ns) -> Ns {
        let (mut top, mut second, mut n) = (0, 0, 0);
        for &(t, c) in &self.samples {
            if now - t > MAX_AGE_NS {
                continue;
            }
            n += 1;
            if c > top {
                second = top;
                top = c;
            } else if c > second {
                second = c;
            }
        }
        match n {
            0 => self.initial,
            WINDOW => second,
            _ => top,
        }
    }
}

struct Task {
    critical: bool,
    period: Ns,
    deadline: Ns,
    variants: Vec<Variant>, // best quality first
    pending: Option<Ns>,    // release time of the newest waiting frame
    last_release: Option<Ns>,
}

#[derive(Debug, PartialEq, Clone, Copy)]
pub enum Decision {
    Run { task: usize, variant: usize, release: Ns },
    /// Nothing may start before this time (or before a new frame arrives).
    Wait { until: Ns },
}

pub struct Scheduler {
    tasks: Vec<Task>,
    margin_pct: i64,
}

/// A critical job as seen by the safety simulation.
struct SimTask {
    next_release: Ns,
    period: Ns,
    deadline: Ns,
    cost: Ns,
}

/// Simulate critical jobs from `t`, earliest deadline first, until the
/// accelerator would be idle. True if every one of them finishes on time.
fn critical_jobs_fit(mut t: Ns, mut sim: Vec<SimTask>) -> bool {
    for _ in 0..MAX_SIM_JOBS {
        let next = sim
            .iter_mut()
            .filter(|s| s.next_release <= t)
            .min_by_key(|s| s.next_release + s.deadline);
        match next {
            None => return true, // idle: whatever we started no longer has any effect
            Some(s) => {
                t += s.cost;
                if t > s.next_release + s.deadline {
                    return false;
                }
                s.next_release += s.period;
            }
        }
    }
    false
}

impl Scheduler {
    pub fn new(margin_pct: i64) -> Self {
        Scheduler { tasks: Vec::new(), margin_pct: margin_pct.max(0) }
    }

    pub fn add_task(&mut self, critical: bool, period: Ns, deadline: Ns) -> usize {
        self.tasks.push(Task {
            critical,
            period: period.max(1),
            deadline: deadline.max(1),
            variants: Vec::new(),
            pending: None,
            last_release: None,
        });
        self.tasks.len() - 1
    }

    /// Add versions best quality first.
    pub fn add_variant(&mut self, task: usize, initial_cost: Ns) -> Option<usize> {
        let t = self.tasks.get_mut(task)?;
        t.variants.push(Variant {
            initial: initial_cost.max(1),
            samples: VecDeque::with_capacity(WINDOW),
        });
        Some(t.variants.len() - 1)
    }

    /// A new frame arrived. It replaces an older one that is still waiting.
    pub fn release(&mut self, task: usize, at: Ns) {
        if let Some(t) = self.tasks.get_mut(task) {
            t.pending = Some(at);
            t.last_release = Some(at);
        }
    }

    pub fn complete(&mut self, task: usize, variant: usize, start: Ns, end: Ns) {
        if let Some(v) = self.tasks.get_mut(task).and_then(|t| t.variants.get_mut(variant)) {
            if v.samples.len() == WINDOW {
                v.samples.pop_front();
            }
            v.samples.push_back((end, (end - start).max(1)));
        }
    }

    pub fn cost(&self, task: usize, variant: usize, now: Ns) -> Ns {
        let c = self.tasks[task].variants[variant].estimate(now);
        c + c * self.margin_pct / 100
    }

    /// The critical jobs from now on, leaving out the frame of `skip` that is
    /// about to run. A frame that is overdue is assumed to arrive right now.
    fn critical_view(&self, now: Ns, skip: Option<usize>, lightest: bool) -> Vec<SimTask> {
        let mut out = Vec::new();
        for (i, t) in self.tasks.iter().enumerate() {
            if !t.critical || t.variants.is_empty() {
                continue;
            }
            let expected = t.last_release.map_or(now, |r| r + t.period).max(now);
            let next_release = match t.pending {
                Some(r) if skip != Some(i) => r,
                _ => expected,
            };
            let v = if lightest { t.variants.len() - 1 } else { 0 };
            out.push(SimTask {
                next_release,
                period: t.period,
                deadline: t.deadline,
                cost: self.cost(i, v, now),
            });
        }
        out
    }

    pub fn next(&mut self, now: Ns) -> Decision {
        // A frame past its deadline can only waste time that other jobs need.
        for t in &mut self.tasks {
            if t.pending.map_or(false, |r| now >= r + t.deadline) {
                t.pending = None;
            }
        }
        let mut ready: Vec<usize> = (0..self.tasks.len())
            .filter(|&i| self.tasks[i].pending.is_some() && !self.tasks[i].variants.is_empty())
            .collect();
        ready.sort_by_key(|&i| {
            let t = &self.tasks[i];
            (!t.critical, t.pending.unwrap() + t.deadline, i)
        });

        // Can the critical jobs all run at full quality? If not, plan with their
        // lightest versions, otherwise normal jobs would be locked out forever.
        let plan_light = !critical_jobs_fit(now, self.critical_view(now, None, false));

        for i in ready {
            let release = self.tasks[i].pending.unwrap();
            let own_deadline = release + self.tasks[i].deadline;
            let n = self.tasks[i].variants.len();
            let critical = self.tasks[i].critical;
            let mut chosen = None;
            for v in 0..n {
                let end = now + self.cost(i, v, now);
                if end <= own_deadline
                    && critical_jobs_fit(end, self.critical_view(now, Some(i), critical || plan_light))
                {
                    chosen = Some(v);
                    break;
                }
            }
            // A critical job always runs: a tight estimate may still make it.
            if chosen.is_none() && critical {
                chosen = Some(n - 1);
            }
            if let Some(variant) = chosen {
                self.tasks[i].pending = None;
                return Decision::Run { task: i, variant, release };
            }
        }
        Decision::Wait { until: self.next_event(now) }
    }

    fn next_event(&self, now: Ns) -> Ns {
        self.tasks
            .iter()
            .map(|t| t.last_release.map_or(now, |r| r + t.period))
            .filter(|&t| t > now)
            .min()
            .unwrap_or(now + 1_000_000)
    }
}

// ---------------------------------------------------------------- C interface

#[repr(C)]
pub struct CDecision {
    pub run: i32, // 1 = run, 0 = wait
    pub task: i32,
    pub variant: i32,
    pub release_ns: i64,
    pub wait_until_ns: i64,
}

#[no_mangle]
pub extern "C" fn vs_sched_new(margin_pct: i32) -> *mut Scheduler {
    Box::into_raw(Box::new(Scheduler::new(margin_pct as i64)))
}

/// # Safety
/// `s` must come from vs_sched_new and must not be used afterwards.
#[no_mangle]
pub unsafe extern "C" fn vs_sched_free(s: *mut Scheduler) {
    if !s.is_null() {
        drop(Box::from_raw(s));
    }
}

/// # Safety
/// `s` must be a live scheduler, used by one thread at a time.
#[no_mangle]
pub unsafe extern "C" fn vs_sched_add_task(s: *mut Scheduler, critical: i32, period: i64, deadline: i64) -> i32 {
    (*s).add_task(critical != 0, period, deadline) as i32
}

/// Returns the variant number, or -1 if the task does not exist.
/// # Safety
/// See vs_sched_add_task.
#[no_mangle]
pub unsafe extern "C" fn vs_sched_add_variant(s: *mut Scheduler, task: i32, cost: i64) -> i32 {
    (*s).add_variant(task as usize, cost).map_or(-1, |v| v as i32)
}

/// # Safety
/// See vs_sched_add_task.
#[no_mangle]
pub unsafe extern "C" fn vs_sched_release(s: *mut Scheduler, task: i32, at: i64) {
    (*s).release(task as usize, at)
}

/// # Safety
/// See vs_sched_add_task.
#[no_mangle]
pub unsafe extern "C" fn vs_sched_complete(s: *mut Scheduler, task: i32, variant: i32, start: i64, end: i64) {
    (*s).complete(task as usize, variant as usize, start, end)
}

/// # Safety
/// See vs_sched_add_task. `out` must point to a writable CDecision.
#[no_mangle]
pub unsafe extern "C" fn vs_sched_next(s: *mut Scheduler, now: i64, out: *mut CDecision) {
    *out = match (*s).next(now) {
        Decision::Run { task, variant, release } => CDecision {
            run: 1, task: task as i32, variant: variant as i32, release_ns: release, wait_until_ns: 0,
        },
        Decision::Wait { until } => CDecision { run: 0, task: -1, variant: -1, release_ns: 0, wait_until_ns: until },
    };
}
