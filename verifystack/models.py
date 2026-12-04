"""Demo models.

make_mobilenet_v2(): builds a model with the exact MobileNetV2 layer
structure (the classic small vision network used on phones and drones) but
with random weights, using only numpy + the `onnx` package. No internet or
PyTorch needed. Random weights are fine for timing, and for checking that an
optimized copy gives the same outputs as the original. They are NOT a useful
classifier: for real accuracy numbers use a trained model (fetch_model, or
export your own, see README).
"""
import os
import sys

import numpy as np

ZOO = {
    # ONNX Model Zoo, trained on ImageNet. opset 12 works with TensorRT 8.2 (Jetson Nano).
    "mobilenetv2": "https://github.com/onnx/models/raw/main/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx",
    "resnet18": "https://github.com/onnx/models/raw/main/validated/vision/classification/resnet/model/resnet18-v1-7.onnx",
    "squeezenet": "https://github.com/onnx/models/raw/main/validated/vision/classification/squeezenet/model/squeezenet1.1-7.onnx",
}


def fetch_model(name, out_path):
    try:
        from urllib.request import urlretrieve
    except ImportError:  # pragma: no cover
        from urllib import urlretrieve
    url = ZOO[name]
    print("downloading", url)
    urlretrieve(url, out_path)
    if os.path.getsize(out_path) < 10000:
        raise RuntimeError("download looks wrong (file too small); try the URL in a browser: " + url)
    return out_path


def make_mobilenet_v2(out_path, resolution=224, num_classes=1000, width=1.0, seed=0, opset=13):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.RandomState(seed)
    nodes, inits = [], []
    counter = [0]

    def uid(prefix):
        counter[0] += 1
        return "{}_{}".format(prefix, counter[0])

    def const(name, arr):
        inits.append(numpy_helper.from_array(arr.astype(np.float32), name))
        return name

    def conv(x, cin, cout, k, stride=1, groups=1, act=True, gain=1.0):
        name = uid("conv")
        fan_in = (cin // groups) * k * k
        w = rng.standard_normal((cout, cin // groups, k, k)) * np.sqrt(2.0 / fan_in) * gain
        b = rng.standard_normal(cout) * 0.01
        y = name + "_out"
        nodes.append(helper.make_node("Conv", [x, const(name + "_w", w), const(name + "_b", b)], [y], name=name,
                                      kernel_shape=[k, k], strides=[stride, stride], group=groups,
                                      pads=[k // 2] * 4))
        if act:  # ReLU6, as in MobileNetV2
            z = name + "_relu6"
            nodes.append(helper.make_node("Clip", [y, "c_zero", "c_six"], [z], name=name + "_clip"))
            y = z
        return y

    def ch(c):
        return max(8, int(c * width + 4) // 8 * 8)

    const("c_zero", np.array(0.0))
    const("c_six", np.array(6.0))
    x = conv("input", 3, ch(32), 3, stride=2)
    cin = ch(32)
    settings = [(1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 3, 2), (6, 64, 4, 2), (6, 96, 3, 1), (6, 160, 3, 2), (6, 320, 1, 1)]
    for t, c, n, s in settings:
        cout = ch(c)
        for i in range(n):
            stride = s if i == 0 else 1
            hidden = cin * t
            h = conv(x, cin, hidden, 1) if t != 1 else x
            h = conv(h, hidden, hidden, 3, stride=stride, groups=hidden)
            h = conv(h, hidden, cout, 1, act=False, gain=0.5)
            if stride == 1 and cin == cout:
                y = uid("add")
                nodes.append(helper.make_node("Add", [x, h], [y], name=y))
                h = y
            x, cin = h, cout
    x = conv(x, cin, 1280, 1)
    nodes.append(helper.make_node("GlobalAveragePool", [x], ["gap"], name="gap"))
    nodes.append(helper.make_node("Flatten", ["gap"], ["flat"], name="flatten", axis=1))
    w = rng.standard_normal((num_classes, 1280)) * np.sqrt(1.0 / 1280) * 4.0
    nodes.append(helper.make_node("Gemm", ["flat", const("fc_w", w), const("fc_b", np.zeros(num_classes))],
                                  ["logits"], name="classifier", transB=1))
    graph = helper.make_graph(
        nodes, "mobilenetv2_random",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, resolution, resolution])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, num_classes])], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)],
                              producer_name="verifystack")
    model.ir_version = 7  # readable by older runtimes (TensorRT 8.2, onnxruntime 1.10)
    onnx.checker.check_model(model)
    _normalize_classifier(model, resolution, rng)
    d = os.path.dirname(os.path.abspath(out_path))
    if not os.path.isdir(d):
        os.makedirs(d)
    onnx.save(model, out_path)
    return out_path


def _normalize_classifier(model, resolution, rng, n=16):
    """Make the random network's output depend on its input.

    With random weights, the pooled features are almost the same for every
    image, so every input would get the same "class". We measure the feature
    mean/std on a few random inputs and fold a normalization into the last
    layer (like a trained BatchNorm would), so different inputs give different
    top-1 classes. That makes the top-1 agreement check meaningful in the demo.
    """
    import onnxruntime as ort
    from onnx import helper, numpy_helper, TensorProto
    g = model.graph
    g.output.append(helper.make_tensor_value_info("flat", TensorProto.FLOAT, None))
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    feats = np.concatenate([sess.run(["flat"], {"input": rng.standard_normal((1, 3, resolution, resolution))
                                                .astype(np.float32)})[0] for _ in range(n)])
    del g.output[-1]
    mean, std = feats.mean(0), feats.std(0) + 1e-3
    inits = {i.name: i for i in g.initializer}
    w = numpy_helper.to_array(inits["fc_w"]).astype(np.float64)
    w2 = w / std[None, :]
    b2 = -w2.dot(mean)
    inits["fc_w"].CopyFrom(numpy_helper.from_array(w2.astype(np.float32), "fc_w"))
    inits["fc_b"].CopyFrom(numpy_helper.from_array(b2.astype(np.float32), "fc_b"))
