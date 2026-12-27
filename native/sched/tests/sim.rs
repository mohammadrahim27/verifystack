//! Runs the real scheduler against a simulated clock.
use vs_sched::{Decision, Ns, Scheduler};

const MS: Ns = 1_000_000;

struct Job { critical: bool, period: Ns, deadline: Ns, costs: Vec<Ns>, offset: Ns }

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 }
    fn range(&mut self, lo: i64, hi: i64) -> i64 { lo + (self.next() % (hi - lo + 1) as u64) as i64 }
}

/// Returns per job (released, on time, runs per variant).
/// `actual(job, variant, now)` is the true cost of a run.
fn simulate(jobs: &[Job], horizon: Ns, mut actual: impl FnMut(usize, usize, Ns) -> Ns) -> Vec<(u32, u32, Vec<u32>)> {
    let mut s = Scheduler::new(0);
    for j in jobs {
        let t = s.add_task(j.critical, j.period, j.deadline);
        for &c in &j.costs { s.add_variant(t, c); }
    }
    let mut next: Vec<Ns> = jobs.iter().map(|j| j.offset).collect();
    let mut out: Vec<_> = jobs.iter().map(|j| (0, 0, vec![0; j.costs.len()])).collect();
    let mut now = 0;
    while now < horizon {
        for i in 0..jobs.len() {
            while next[i] <= now {
                s.release(i, next[i]);
                // frames whose deadline falls after the end cannot be judged
                if next[i] + jobs[i].deadline <= horizon { out[i].0 += 1; }
                next[i] += jobs[i].period;
            }
        }
        let arrival = *next.iter().min().unwrap();
        match s.next(now) {
            Decision::Run { task, variant, release } => {
                let end = now + actual(task, variant, now);
                s.complete(task, variant, now, end);
                let due = release + jobs[task].deadline;
                if end <= due && due <= horizon { out[task].1 += 1; }
                out[task].2[variant] += 1;
                now = end;
            }
            Decision::Wait { until } => { assert!(until > now); now = until.min(arrival); }
        }
    }
    out
}

/// One feasible critical job plus 1 to 4 normal jobs that together ask for far
/// more than the chip has.
fn random_overload(r: &mut Rng) -> Vec<Job> {
    let period = r.range(10, 60) * MS;
    let deadline = r.range(period * 6 / 10, period);
    let cost = r.range(MS, deadline / 2);
    let mut jobs = vec![Job { critical: true, period, deadline, costs: vec![cost], offset: r.range(0, period) }];
    for _ in 0..r.range(1, 4) {
        let p = r.range(10, 100) * MS;
        let c = r.range(MS, 80 * MS);
        jobs.push(Job { critical: false, period: p, deadline: p, costs: vec![c, c / 3 + 1], offset: r.range(0, p) });
    }
    jobs
}

#[test]
fn normal_jobs_never_make_one_critical_job_late() {
    // The guarantee: when costs are what the scheduler believes, zero misses.
    let mut r = Rng(0x9E3779B97F4A7C15);
    for case in 0..3000 {
        let jobs = random_overload(&mut r);
        let out = simulate(&jobs, 3000 * MS, |t, v, _| jobs[t].costs[v]);
        assert_eq!(out[0].0, out[0].1, "case {case}: critical job was late");
    }
}

#[test]
fn misses_are_rare_when_costs_vary() {
    // Costs vary by 2x at random. A run can be slower than anything measured so
    // far, so zero misses cannot be promised, only few.
    let mut r = Rng(0x9E3779B97F4A7C15);
    let (mut released, mut late) = (0, 0);
    for case in 0..1000 {
        let jobs = random_overload(&mut r);
        let mut r2 = Rng(case + 1);
        let out = simulate(&jobs, 3000 * MS, |t, v, _| r2.range(jobs[t].costs[v] / 2, jobs[t].costs[v]).max(1));
        released += out[0].0;
        late += out[0].0 - out[0].1;
    }
    println!("critical frames late: {late} of {released}");
    assert!((late as f64) < 0.005 * released as f64, "{late} of {released}");
}

#[test]
fn normal_jobs_never_make_two_critical_jobs_late() {
    // Two critical jobs, true cost equal to the estimate. Only cases where the
    // critical jobs are on time when alone count.
    let mut r = Rng(0xD1B54A32D192ED03);
    let mut checked = 0;
    for case in 0..3000 {
        let mut jobs = Vec::new();
        for _ in 0..2 {
            let p = r.range(10, 60) * MS;
            jobs.push(Job { critical: true, period: p, deadline: p, costs: vec![r.range(MS, p * 2 / 5)], offset: r.range(0, p) });
        }
        let costs: Vec<Ns> = jobs.iter().map(|j| j.costs[0]).collect();
        let alone = simulate(&jobs, 3000 * MS, |t, _, _| costs[t]);
        if alone.iter().any(|j| j.0 != j.1) { continue; }
        checked += 1;
        let c = r.range(MS, 60 * MS);
        jobs.push(Job { critical: false, period: 20 * MS, deadline: 60 * MS, costs: vec![c], offset: 0 });
        let out = simulate(&jobs, 3000 * MS, |t, _, _| if t < 2 { costs[t] } else { c });
        for k in 0..2 { assert_eq!(out[k].0, out[k].1, "case {case}: critical job {k} was late"); }
    }
    assert!(checked > 500, "only {checked} feasible cases");
}

#[test]
fn normal_job_uses_lighter_model_when_the_best_does_not_fit() {
    let jobs = [
        Job { critical: true, period: 20 * MS, deadline: 20 * MS, costs: vec![8 * MS], offset: 0 },
        Job { critical: false, period: 40 * MS, deadline: 40 * MS, costs: vec![25 * MS, 6 * MS], offset: 0 },
    ];
    let out = simulate(&jobs, 2000 * MS, |t, v, _| jobs[t].costs[v]);
    assert_eq!(out[0].0, out[0].1);
    assert_eq!(out[1].2[0], 0);
    assert!(out[1].2[1] >= 45);
}

#[test]
fn full_quality_when_there_is_room() {
    let jobs = [
        Job { critical: true, period: 50 * MS, deadline: 50 * MS, costs: vec![5 * MS], offset: 0 },
        Job { critical: false, period: 100 * MS, deadline: 100 * MS, costs: vec![20 * MS, 5 * MS], offset: 0 },
    ];
    let out = simulate(&jobs, 2000 * MS, |t, v, _| jobs[t].costs[v]);
    assert!(out.iter().all(|j| j.0 == j.1));
    assert_eq!(out[1].2[1], 0);
}

#[test]
fn adapts_when_the_chip_slows_down_and_recovers() {
    // Everything takes 2x as long between 4 s and 8 s, as when a hot chip throttles.
    let jobs = [
        Job { critical: true, period: 30 * MS, deadline: 30 * MS, costs: vec![6 * MS], offset: 0 },
        Job { critical: false, period: 60 * MS, deadline: 60 * MS, costs: vec![20 * MS, 5 * MS], offset: 0 },
    ];
    let (mut before, mut hot, mut after) = ([0; 2], [0; 2], [0; 2]);
    let out = simulate(&jobs, 20_000 * MS, |t, v, now| {
        let slow = now >= 4000 * MS && now < 8000 * MS;
        if t == 1 {
            let bucket = if now < 4000 * MS { &mut before } else if slow { &mut hot } else { &mut after };
            bucket[v] += 1;
        }
        jobs[t].costs[v] * if slow { 2 } else { 1 }
    });
    assert_eq!(before[1], 0);
    assert!(hot[1] > hot[0], "should mostly use the light model while hot: {hot:?}");
    assert!(after[0] > after[1], "should return to the best model: {after:?}");
    // It cannot know about a slowdown before measuring it, so a few misses are allowed.
    assert!(out[0].0 - out[0].1 <= 3, "{:?}", out[0]);
}

#[test]
fn expired_and_replaced_frames_do_not_run() {
    let mut s = Scheduler::new(0);
    let t = s.add_task(true, 10 * MS, 10 * MS);
    s.add_variant(t, MS);
    s.release(t, 0);
    assert!(matches!(s.next(10 * MS), Decision::Wait { .. }));
    s.release(t, 10 * MS);
    s.release(t, 20 * MS);
    assert_eq!(s.next(21 * MS), Decision::Run { task: t, variant: 0, release: 20 * MS });
    assert!(matches!(s.next(21 * MS), Decision::Wait { .. }));
}
