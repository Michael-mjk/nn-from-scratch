"""
Neural Networks Project - interactive Streamlit application.

Run:  streamlit run app.py

Four tabs, one per project section:
  1. Forward propagation
  2. Loss, backpropagation and weight update
  3. Regularization
  4. Classification task
"""
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import data
from nn_core import MLP, ACTIVATION_FORMULAS, gradient_check

st.set_page_config(page_title="Neural Networks Project", page_icon="🧠", layout="wide")

C_TRAIN, C_VAL, C_ALT = "#1f77b4", "#d62728", "#2ca02c"
ACTS = list(ACTIVATION_FORMULAS)


# ----------------------------------------------------------------------------
# Small plotting helpers
# ----------------------------------------------------------------------------
def show(fig):
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def draw_network(model, cache, x_labels=None):
    """Draw the network: node = neuron (value inside), edge colour = sign of weight,
    edge width = |weight|."""
    sizes = model.sizes
    max_n = max(sizes)
    fig, ax = plt.subplots(figsize=(1.9 * len(sizes) + 2, 0.75 * max_n + 1.8))
    pos = {}
    for l, n in enumerate(sizes):
        for i in range(n):
            pos[(l, i)] = (l, (n - 1) / 2 - i)
    wmax = max(np.abs(W).max() for W in model.W) or 1.0
    for l, W in enumerate(model.W):
        for i in range(W.shape[0]):
            for j in range(W.shape[1]):
                (x0, y0), (x1, y1) = pos[(l, i)], pos[(l + 1, j)]
                ax.plot([x0, x1], [y0, y1], color="#d62728" if W[i, j] < 0 else "#1f77b4",
                        lw=0.4 + 2.6 * abs(W[i, j]) / wmax, alpha=0.45, zorder=1)
    values = [cache["A"][0][0]] + [cache["A"][l + 1][0] for l in range(model.n_layers)]
    for l, n in enumerate(sizes):
        for i in range(n):
            x, y = pos[(l, i)]
            ax.scatter([x], [y], s=1300, c="white", edgecolors="black", zorder=2)
            ax.text(x, y, f"{values[l][i]:.2f}", ha="center", va="center", fontsize=8, zorder=3)
    titles = ["Input"] + [f"Hidden {k}" for k in range(1, len(sizes) - 1)] + ["Output"]
    for l, t in enumerate(titles):
        ax.text(l, (max_n - 1) / 2 + 0.9, t, ha="center", fontsize=10, fontweight="bold")
    ax.set_xlim(-0.5, len(sizes) - 0.5)
    ax.set_ylim(-(max_n - 1) / 2 - 0.7, (max_n - 1) / 2 + 1.3)
    ax.axis("off")
    ax.set_title("Blue edge = positive weight, red edge = negative weight, thickness = |w|", fontsize=9)
    return fig


def decision_boundary(ax, model, X, y, title):
    pad = 0.6
    xx, yy = np.meshgrid(np.linspace(X[:, 0].min() - pad, X[:, 0].max() + pad, 200),
                         np.linspace(X[:, 1].min() - pad, X[:, 1].max() + pad, 200))
    p = model.predict_proba(np.c_[xx.ravel(), yy.ravel()])[:, 1].reshape(xx.shape)
    ax.contourf(xx, yy, p, levels=20, cmap="RdBu_r", alpha=0.45)
    ax.contour(xx, yy, p, levels=[0.5], colors="black", linewidths=1.2)
    ax.scatter(X[:, 0], X[:, 1], c=np.where(np.asarray(y) == 1, "#d62728", "#1f77b4"), edgecolors="k", linewidths=0.6, s=26)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])


def lr_label(lr):
    return f"lr = {lr:g}"


# ----------------------------------------------------------------------------
# Cached training helpers (the data is tiny, so this makes sliders feel live)
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def train_section2(task, act, hidden, lr, iters, seed):
    if task == "Regression: y = sin(x) + noise":
        X, y = data.regression_data()
        net = MLP([1, hidden, hidden, 1], act, "linear", seed=seed)
    else:
        X, y = data.moons_data()
        net = MLP([2, hidden, hidden, 2], act, "softmax", seed=seed)
    hist = net.fit(X, y, epochs=iters, lr=lr)
    return net, hist


@st.cache_data(show_spinner=False)
def train_section3(act, hidden, epochs, lr, l1, l2, wd, dropout, seed):
    Xtr, ytr, Xva, yva = data.overfit_data()
    net = MLP([2, hidden, hidden, 2], act, "softmax", seed=seed)
    hist = net.fit(Xtr, ytr, Xva, yva, epochs=epochs, lr=lr, l1=l1, l2=l2,
                   weight_decay=wd, dropout=dropout, seed=seed)
    return net, hist


@st.cache_data(show_spinner=False)
def sweep_section3(kind, values, act, hidden, epochs, lr, seed):
    Xtr, ytr, Xva, yva = data.overfit_data()
    rows = []
    for v in values:
        net = MLP([2, hidden, hidden, 2], act, "softmax", seed=seed)
        kw = {kind: v}
        h = net.fit(Xtr, ytr, Xva, yva, epochs=epochs, lr=lr, seed=seed, **kw)
        rows.append({"strength": v, "train_loss": h["train_loss"][-1], "val_loss": h["val_loss"][-1],
                     "val_acc": h["val_acc"][-1], "best_val_loss": float(np.min(h["val_loss"]))})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def load_dataset(key):
    return data.load_classification(key)


# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.title("🧠 Neural Networks Project")
st.caption("A neural network built from scratch with NumPy - forward pass, backpropagation, "
           "regularization and a classifier. Every control below re-runs the real code.")

tab1, tab2, tab3, tab4 = st.tabs(["1 · Forward propagation", "2 · Loss, backprop, update",
                                  "3 · Regularization", "4 · Classification"])

# ============================================================================
# SECTION 1 - FORWARD PROPAGATION
# ============================================================================
with tab1:
    st.header("Section 1 - Forward propagation")
    st.markdown("Each layer does a **multiply-add**  `z = a_prev · W + b`  and then applies the "
                "**activation**  `a = f(z)`.  Choose the architecture, type the inputs, and watch every layer.")

    c1, c2, c3, c4 = st.columns(4)
    n_in = c1.slider("Number of inputs", 1, 8, 3, key="s1_nin")
    n_hid = c2.slider("Hidden layers (≥ 2)", 2, 5, 2, key="s1_nhid")
    act1 = c3.selectbox("Hidden activation", ACTS, index=0, key="s1_act",
                        help="Formula: " + ", ".join(f"{k}: {v}" for k, v in ACTIVATION_FORMULAS.items()))
    out1 = c4.selectbox("Output layer", ["linear", "softmax"], key="s1_out")

    c5, c6 = st.columns([3, 1])
    with c5:
        st.write("Neurons in each hidden layer")
        cols = st.columns(n_hid)
        hidden_sizes = [cols[i].number_input(f"Hidden {i + 1}", 1, 8, 4, key=f"s1_h{i}_{n_hid}") for i in range(n_hid)]
    n_out = c6.number_input("Output neurons", 2 if out1 == "softmax" else 1, 5, 2 if out1 == "softmax" else 1, key=f"s1_nout_{out1}")
    seed1 = st.number_input("Random seed for the weights (change it to get new weights)", 0, 9999, 8, key="s1_seed")

    st.subheader("Input values")
    icols = st.columns(n_in)
    x_in = [icols[i].number_input(f"x{i + 1}", value=float([0.5, -1.0, 2.0, 0.3, -0.7, 1.2, 0.0, 0.9][i]),
                                  step=0.1, format="%.2f", key=f"s1_x{i}") for i in range(n_in)]

    net1 = MLP([n_in] + [int(h) for h in hidden_sizes] + [int(n_out)], act1, out1, seed=int(seed1))
    y1, cache1 = net1.forward(x_in)

    left, right = st.columns([3, 2])
    with left:
        show(draw_network(net1, cache1))
    with right:
        st.subheader("Output")
        names = [f"y{k + 1}" for k in range(int(n_out))]
        st.dataframe(pd.DataFrame(y1, columns=names).round(4), hide_index=True)
        if out1 == "softmax":
            st.caption(f"Softmax outputs sum to {y1.sum():.4f}; predicted class = {int(y1.argmax()) + 1}")
        manual = net1.forward_manual(x_in)
        diff = float(np.max(np.abs(np.array(manual[-1]['a']) - y1[0])))
        st.success(f"Hand-written loops vs. vectorised NumPy: max difference = {diff:.1e}")

    st.subheader("Values of every layer")
    for l in range(net1.n_layers):
        is_out = l == net1.n_layers - 1
        fname = out1 if is_out else act1
        label = "Output layer" if is_out else f"Hidden layer {l + 1}"
        with st.expander(f"{label}  -  W: {net1.W[l].shape[0]}×{net1.W[l].shape[1]},  activation: {fname}", expanded=(l == 0)):
            a_prev = cache1["A"][l][0]
            z = cache1["Z"][l][0]
            a = cache1["A"][l + 1][0]
            st.markdown(f"**Input to this layer:** `{np.round(a_prev, 4).tolist()}`")
            tbl = pd.DataFrame({"z = a·W + b": z, f"a = {fname}(z)": a},
                               index=[f"neuron {j + 1}" for j in range(len(z))]).round(4)
            st.dataframe(tbl)
            w_df = pd.DataFrame(net1.W[l].round(3), index=[f"in {i + 1}" for i in range(net1.W[l].shape[0])],
                                columns=[f"neuron {j + 1}" for j in range(net1.W[l].shape[1])])
            w_df.loc["bias"] = net1.b[l][0].round(3)
            st.caption("Weights W (rows = inputs) and biases b")
            st.dataframe(w_df)

    st.subheader("One neuron, multiply-add by hand")
    hc1, hc2 = st.columns(2)
    layer_pick = hc1.selectbox("Layer", list(range(1, net1.n_layers + 1)), key="s1_layer")
    neuron_pick = hc2.selectbox("Neuron", list(range(1, net1.sizes[layer_pick] + 1)), key="s1_neuron")
    l, j = layer_pick - 1, neuron_pick - 1
    a_prev = cache1["A"][l][0]
    terms = [f"({a_prev[i]:.3f} × {net1.W[l][i, j]:.3f})" for i in range(len(a_prev))]
    z_val = float(cache1["Z"][l][0, j])
    st.code(f"z = " + " + ".join(terms) + f" + {net1.b[l][0, j]:.3f}\n"
            f"  = {z_val:.4f}\n"
            + (f"a = {act1}(z) = {float(net1.act(np.array([z_val]))[0]):.4f}   [{ACTIVATION_FORMULAS[act1]}]"
               if l < net1.n_layers - 1 else
               ("a = softmax over the layer's z values" if out1 == "softmax" else "a = z   (linear output)")))

# ============================================================================
# SECTION 2 - LOSS, BACKPROP, UPDATE
# ============================================================================
with tab2:
    st.header("Section 2 - Loss, backpropagation and weight update")
    st.markdown("""
* **Loss of one example:** regression `½·(ŷ − y)²`, classification `−log(p of the true class)`
* **Cost of a dataset:** the mean of the example losses, `J = (1/m)·Σ loss`
* **Backpropagation:** the chain rule, layer by layer, gives `∂J/∂W` for every weight
* **Update rule:** `W ← W − lr · ∂J/∂W`
""")
    t1, t2, t3, t4 = st.columns(4)
    task = t1.selectbox("Task", ["Regression: y = sin(x) + noise", "Classification: two moons"], key="s2_task")
    act2 = t2.selectbox("Hidden activation", ACTS, index=ACTS.index("tanh"), key="s2_act")
    hid2 = t3.slider("Neurons per hidden layer", 2, 32, 8, key="s2_hid")
    seed2 = t4.number_input("Seed", 0, 9999, 0, key="s2_seed")
    is_reg = task.startswith("Regression")

    # ---- loss of one example, cost of the dataset
    st.subheader("A · Loss of one example and cost of the dataset")
    net0 = MLP([1 if is_reg else 2, hid2, hid2, 1 if is_reg else 2], act2, "linear" if is_reg else "softmax", seed=int(seed2))
    Xd, yd = data.regression_data() if is_reg else data.moons_data()
    ex = st.slider("Example index", 0, len(Xd) - 1, 0, key="s2_ex")
    yh, _ = net0.forward(Xd[ex])
    ytrue = yd[ex]
    el = net0.example_loss(yh, ytrue)
    cc1, cc2, cc3 = st.columns(3)
    cc1.metric("Prediction ŷ (untrained net)", f"{yh[0, 0]:.3f}" if is_reg else f"P(class 1) = {yh[0, 1]:.3f}")
    cc2.metric("True y", f"{float(ytrue[0]):.3f}" if is_reg else f"{int(ytrue)}")
    cc3.metric("Loss of this example", f"{el:.4f}")
    st.metric("Cost over the whole dataset (untrained net)", f"{net0.cost(Xd, yd):.4f}")

    # ---- gradient check
    st.subheader("B · Backpropagation vs. numerical gradient check")
    st.markdown("For each parameter: `numeric = (J(w+ε) − J(w−ε)) / 2ε`. If backprop is correct, the two numbers agree.")
    gc_n = st.slider("Examples used in the check", 2, 20, 6, key="s2_gcn")
    rows, max_err = gradient_check(net0, Xd[:gc_n], yd[:gc_n])
    g1, g2 = st.columns([1, 2])
    with g1:
        st.metric("Parameters checked", len(rows))
        st.metric("Max relative error", f"{max_err:.2e}")
        if max_err < 1e-6:
            st.success("PASS - backprop matches the numerical gradient")
        elif max_err < 1e-4:
            st.warning("OK - small difference (a ReLU kink can cause this)")
        else:
            st.error("FAIL - check the backward pass")
    with g2:
        df = pd.DataFrame(rows).sort_values("rel_error", ascending=False).head(10)
        st.caption("Ten parameters with the largest relative error")
        st.dataframe(df.style.format({"analytic": "{:.8f}", "numeric": "{:.8f}", "rel_error": "{:.2e}"}), hide_index=True)

    # ---- one update step
    st.subheader("C · One weight-update step, by hand")
    lr_demo = st.select_slider("Learning rate for the demo step", [0.001, 0.01, 0.05, 0.1, 0.3, 1.0], value=0.1, key="s2_lrdemo")
    _, cch = net0.forward(Xd)
    dW0, _ = net0.backward(cch, yd)
    k = min(4, net0.W[0].size)
    flat_idx = list(np.ndindex(net0.W[0].shape))[:k]
    demo = pd.DataFrame({
        "weight": [f"W1[{i},{j}]" for i, j in flat_idx],
        "old w": [net0.W[0][i, j] for i, j in flat_idx],
        "gradient ∂J/∂w": [dW0[0][i, j] for i, j in flat_idx],
        "new w = w − lr·grad": [net0.W[0][i, j] - lr_demo * dW0[0][i, j] for i, j in flat_idx]})
    st.dataframe(demo.style.format({c: "{:.5f}" for c in demo.columns[1:]}), hide_index=True)

    # ---- training: cost vs iterations
    st.subheader("D · Gradient descent: cost against iterations")
    lc1, lc2 = st.columns([1, 2])
    iters = lc1.slider("Iterations", 50, 2000, 400, step=50, key="s2_iters")
    lr_options = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
    lr_user = lc1.select_slider("Learning rate (your choice)", lr_options, value=0.1 if is_reg else 0.3, key=f"s2_lr_{is_reg}")
    lc1.markdown("**Compare three learning rates**")
    defaults = (0.005, 0.1, 2.0) if is_reg else (0.01, 0.3, 3.0)
    lrs3 = [lc1.number_input(f"Learning rate {i + 1}", min_value=1e-5, max_value=50.0, value=defaults[i], format="%.5f", key=f"s2_lr3_{is_reg}_{i}") for i in range(3)]

    net_u, h_u = train_section2(task, act2, hid2, lr_user, iters, int(seed2))
    with lc2:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        ax = axes[0]
        for lr_i, col in zip(lrs3, ("#ff7f0e", C_TRAIN, C_VAL)):
            _, h = train_section2(task, act2, hid2, lr_i, iters, int(seed2))
            y = np.array(h["cost"])
            y = np.where(np.isfinite(y), y, np.nan)
            ax.plot(y, label=lr_label(lr_i) + (" (diverged)" if h["diverged"] else ""), color=col, lw=1.8)
        ax.plot(h_u["cost"], "k--", lw=1.2, label=f"your choice: {lr_label(lr_user)}")
        ax.set_xlabel("iteration"); ax.set_ylabel("cost J")
        top = np.nanpercentile(np.array(h_u["cost"]), 99) * 3 if np.isfinite(h_u["cost"]).all() else 5
        ax.set_ylim(0, max(top, 1.0))
        ax.set_title("Cost vs. iterations (y-axis clipped)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
        ax = axes[1]
        if is_reg:
            gx = np.linspace(-3, 3, 300).reshape(-1, 1)
            ax.scatter(Xd, yd, s=14, c="gray", label="data")
            ax.plot(gx, np.sin(gx), "g--", lw=1, label="true sin(x)")
            ax.plot(gx, net_u.predict(gx), color=C_VAL, lw=2, label="network")
            ax.legend(fontsize=8)
        else:
            decision_boundary(ax, net_u, Xd, yd, "Decision boundary (your learning rate)")
        ax.set_title(("Fit" if is_reg else "Decision boundary") + f" after {iters} iterations")
        fig.tight_layout()
        show(fig)
    final = pd.DataFrame({"learning rate": lrs3 + [lr_user],
                          "final cost": [train_section2(task, act2, hid2, l_, iters, int(seed2))[1]["cost"][-1] for l_ in lrs3] + [h_u["cost"][-1]]})
    st.dataframe(final.style.format({"final cost": "{:.5f}", "learning rate": "{:g}"}), hide_index=True)
    st.info("Too small → slow progress.  Too large → the cost oscillates or explodes (diverges).  "
            "A good learning rate falls quickly and smoothly.")

# ============================================================================
# SECTION 3 - REGULARIZATION
# ============================================================================
with tab3:
    st.header("Section 3 - Regularization")
    st.markdown("""
A large network trained on a **small noisy dataset** memorises the noise: the **training** error keeps falling
while the **validation** error rises → *overfitting*. Regularization fights it:

* **L1:** adds `λ₁ · Σ|w|` to the cost (pushes weights to exactly 0)
* **L2:** adds `(λ₂/2) · Σw²` to the cost (shrinks all weights)
* **Weight decay:** shrinks the weights at every update, `w ← w·(1 − lr·wd)`
* **Dropout:** randomly switches off a fraction of hidden neurons during training
""")
    s1, s2_, s3_, s4_ = st.columns(4)
    act3 = s1.selectbox("Hidden activation", ACTS, index=ACTS.index("tanh"), key="s3_act")
    hid3 = s2_.slider("Neurons per hidden layer (2 layers)", 8, 128, 64, step=8, key="s3_hid")
    epochs3 = s3_.slider("Epochs", 200, 3000, 2500, step=100, key="s3_ep")
    lr3 = s4_.select_slider("Learning rate", [0.01, 0.03, 0.05, 0.1, 0.3], value=0.05, key="s3_lr")

    st.subheader("Regularization controls")
    r1, r2, r3, r4 = st.columns(4)
    l1v = r1.slider("L1 strength λ₁", 0.0, 0.01, 0.0, step=0.0005, format="%.4f", key="s3_l1")
    l2v = r2.slider("L2 strength λ₂", 0.0, 0.1, 0.01, step=0.001, format="%.3f", key="s3_l2")
    wdv = r3.slider("Weight decay", 0.0, 0.1, 0.0, step=0.005, format="%.3f", key="s3_wd")
    drv = r4.slider("Dropout rate", 0.0, 0.8, 0.0, step=0.05, key="s3_dr")

    net_b, h_b = train_section3(act3, hid3, epochs3, lr3, 0.0, 0.0, 0.0, 0.0, 0)
    net_r, h_r = train_section3(act3, hid3, epochs3, lr3, l1v, l2v, wdv, drv, 0)
    Xtr3, ytr3, Xva3, yva3 = data.overfit_data()

    fig, axes = plt.subplots(1, 3, figsize=(15, 3.9))
    for ax, h, ttl in ((axes[0], h_b, "Without regularization"), (axes[1], h_r, "With your regularization")):
        ax.plot(h["train_loss"], color=C_TRAIN, label="training loss")
        ax.plot(h["val_loss"], color=C_VAL, label="validation loss")
        bv = int(np.argmin(h["val_loss"]))
        ax.axvline(bv, color="gray", ls=":", lw=1)
        ax.annotate(f"min val loss\nepoch {bv}", (bv, h["val_loss"][bv]), xytext=(bv + epochs3 * 0.05, h["val_loss"][bv] * 0.55 + 0.1),
                    fontsize=8, arrowprops=dict(arrowstyle="->", color="gray"))
        ax.set_title(ttl); ax.set_xlabel("epoch"); ax.set_ylabel("loss (cross-entropy)")
        ax.set_ylim(0, max(1.0, np.nanmax(h_b["val_loss"]) * 1.05)); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    decision_boundary(axes[2], net_r, Xtr3, ytr3, "Decision boundary (regularized) - training points")
    fig.tight_layout()
    show(fig)

    def summary(h, tag):
        return {"model": tag, "train loss": h["train_loss"][-1], "val loss": h["val_loss"][-1],
                "gap (val − train)": h["val_loss"][-1] - h["train_loss"][-1],
                "train acc": h["train_acc"][-1], "val acc": h["val_acc"][-1],
                "best val loss": float(np.min(h["val_loss"])), "best epoch": int(np.argmin(h["val_loss"]))}
    comp = pd.DataFrame([summary(h_b, "Unregularized"), summary(h_r, "Regularized")])
    st.dataframe(comp.style.format({c: "{:.3f}" for c in comp.columns[1:] if c != "best epoch"}), hide_index=True)
    gap_b, gap_r = h_b["val_loss"][-1] - h_b["train_loss"][-1], h_r["val_loss"][-1] - h_r["train_loss"][-1]
    if h_b["val_loss"][-1] > min(h_b["val_loss"]) * 1.2:
        st.warning(f"Overfitting case: the unregularized validation loss rose from {min(h_b['val_loss']):.3f} "
                   f"(epoch {int(np.argmin(h_b['val_loss']))}) to {h_b['val_loss'][-1]:.3f} while the training loss fell to {h_b['train_loss'][-1]:.3f}.")
    if h_r["val_loss"][-1] < h_b["val_loss"][-1]:
        st.success(f"Your regularization lowered the final validation loss from {h_b['val_loss'][-1]:.3f} to {h_r['val_loss'][-1]:.3f} "
                   f"and shrank the train/validation gap from {gap_b:.3f} to {gap_r:.3f}.")

    wn = lambda m_: float(sum(np.sum(W ** 2) for W in m_.W) ** 0.5)
    wz = lambda m_: float(sum(np.sum(np.abs(W) < 1e-3) for W in m_.W) / sum(W.size for W in m_.W))
    st.caption(f"Weight norm ‖W‖: {wn(net_b):.2f} (unregularized) → {wn(net_r):.2f} (regularized).  "
               f"Fraction of weights ≈ 0: {wz(net_b):.1%} → {wz(net_r):.1%}")

    # ---- strength sweep
    st.subheader("How is the penalty strength chosen?")
    st.markdown("Train the network once per value of the strength and compare the **validation** loss. "
                "Pick the strength with the lowest validation loss (too small → still overfits, too large → underfits).")
    kind_label = st.radio("Sweep over", ["L2 strength", "L1 strength", "Weight decay", "Dropout rate"], horizontal=True, key="s3_kind")
    grids = {"L2 strength": ("l2", (0.0, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1)),
             "L1 strength": ("l1", (0.0, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03)),
             "Weight decay": ("weight_decay", (0.0, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1)),
             "Dropout rate": ("dropout", (0.0, 0.1, 0.2, 0.3, 0.5, 0.7))}
    kind, vals = grids[kind_label]
    with st.spinner("Training one network per value..."):
        sw = sweep_section3(kind, vals, act3, hid3, epochs3, lr3, 0)
    best = int(sw["val_loss"].idxmin())
    fig, ax = plt.subplots(figsize=(7, 3.5))
    xs = np.arange(len(sw))
    ax.plot(xs, sw["train_loss"], "o-", color=C_TRAIN, label="training loss")
    ax.plot(xs, sw["val_loss"], "o-", color=C_VAL, label="validation loss")
    ax.scatter([best], [sw["val_loss"][best]], s=220, facecolors="none", edgecolors="k", lw=2, zorder=5, label="best validation")
    ax.set_xticks(xs); ax.set_xticklabels([f"{v:g}" for v in sw["strength"]])
    ax.set_xlabel(kind_label); ax.set_ylabel("final loss"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    show(fig)
    st.dataframe(sw.style.format({"strength": "{:g}", "train_loss": "{:.3f}", "val_loss": "{:.3f}",
                                  "val_acc": "{:.3f}", "best_val_loss": "{:.3f}"}), hide_index=True)
    st.success(f"Best {kind_label.lower()} on this data: **{sw['strength'][best]:g}** (validation loss {sw['val_loss'][best]:.3f}).")

# ============================================================================
# SECTION 4 - CLASSIFICATION
# ============================================================================
with tab4:
    st.header("Section 4 - Classification task")
    st.markdown("Pick a dataset (split **60 % train / 20 % validation / 20 % test**), build the classifier, train it with a "
                "**validation set** and **early stopping**, then read the **test** accuracy and confusion matrix.")

    with st.form("s4_form"):
        f1, f2, f3 = st.columns(3)
        ds_name = f1.selectbox("Dataset", list(data.CLASSIFICATION_DATASETS), key="s4_ds")
        h1 = f2.number_input("Hidden layer 1 neurons", 2, 256, 32, key="s4_h1")
        h2 = f3.number_input("Hidden layer 2 neurons", 2, 256, 16, key="s4_h2")
        g1, g2, g3, g4 = st.columns(4)
        act4 = g1.selectbox("Activation", ACTS, key="s4_act")
        opt4 = g2.selectbox("Optimizer", ["adam", "sgd"], key="s4_opt")
        lr4 = g3.select_slider("Learning rate", [0.0005, 0.001, 0.003, 0.01, 0.03, 0.1], value=0.01, key="s4_lr")
        bs4 = g4.select_slider("Batch size", [16, 32, 64, 128], value=32, key="s4_bs")
        k1, k2, k3, k4 = st.columns(4)
        ep4 = k1.slider("Max epochs", 20, 500, 200, step=10, key="s4_ep")
        es4 = k2.checkbox("Early stopping", value=True, key="s4_es")
        pat4 = k3.slider("Patience (epochs)", 3, 50, 10, key="s4_pat")
        dr4 = k4.slider("Dropout", 0.0, 0.5, 0.0, step=0.05, key="s4_dr")
        l24 = st.slider("L2 strength", 0.0, 0.01, 0.0, step=0.0005, format="%.4f", key="s4_l2")
        submitted = st.form_submit_button("🚀 Train the classifier", type="primary")

    if submitted or "s4_result" not in st.session_state:
        d = load_dataset(data.CLASSIFICATION_DATASETS[ds_name])
        n_feat, n_cls = d["X_train"].shape[1], len(d["class_names"])
        model4 = MLP([n_feat, int(h1), int(h2), n_cls], act4, "softmax", seed=0)
        with st.spinner("Training..."):
            hist4 = model4.fit(d["X_train"], d["y_train"], d["X_val"], d["y_val"], epochs=ep4, lr=lr4,
                               batch_size=bs4, optimizer=opt4, l2=l24, dropout=dr4,
                               early_stopping=es4, patience=pat4, seed=0)
        st.session_state["s4_result"] = dict(d=d, model=model4, hist=hist4, ds_name=ds_name, es=es4, ep=ep4)

    R = st.session_state["s4_result"]
    d, model4, hist4 = R["d"], R["model"], R["hist"]
    st.caption(f"Dataset: **{R['ds_name']}** - train {len(d['y_train'])} · validation {len(d['y_val'])} · test {len(d['y_test'])}")

    pred_test = model4.predict(d["X_test"])
    acc_test = float(np.mean(pred_test == d["y_test"]))
    n_ep = len(hist4["train_loss"]) - 1
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test accuracy", f"{acc_test:.1%}")
    m2.metric("Train accuracy (final)", f"{hist4['train_acc'][-1]:.1%}")
    m3.metric("Validation accuracy (final)", f"{hist4['val_acc'][-1]:.1%}")
    m4.metric("Epochs run", f"{n_ep}" + (f" / {R['ep']}" if R["es"] else ""))
    if R["es"] and hist4["stopped_epoch"]:
        st.info(f"Early stopping triggered at epoch {hist4['stopped_epoch']}; the weights from the best epoch "
                f"({hist4['best_epoch']}, lowest validation loss) were restored.")
    elif R["es"]:
        st.info("Early stopping was on but never triggered - training used all epochs.")

    st.subheader("Training history")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, (a_, b_), yl in ((axes[0], ("train_loss", "val_loss"), "loss"), (axes[1], ("train_acc", "val_acc"), "accuracy")):
        ax.plot(hist4[a_], color=C_TRAIN, label="train")
        ax.plot(hist4[b_], color=C_VAL, label="validation")
        if hist4["best_epoch"] is not None:
            ax.axvline(hist4["best_epoch"], color=C_ALT, ls="--", lw=1.2, label=f"best epoch ({hist4['best_epoch']})")
        if hist4["stopped_epoch"]:
            ax.axvline(hist4["stopped_epoch"], color="gray", ls=":", lw=1.2, label="early stop")
        ax.set_xlabel("epoch"); ax.set_ylabel(yl); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    show(fig)

    st.subheader("Test-set results")
    cm_col, rep_col = st.columns([1, 1])
    n_cls = len(d["class_names"])
    cm = np.zeros((n_cls, n_cls), dtype=int)
    for t, p in zip(d["y_test"], pred_test):
        cm[t, p] += 1
    with cm_col:
        fig, ax = plt.subplots(figsize=(4.6 + 0.15 * n_cls, 4 + 0.12 * n_cls))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(n_cls)); ax.set_yticks(range(n_cls))
        ax.set_xticklabels(d["class_names"], rotation=45, ha="right", fontsize=8); ax.set_yticklabels(d["class_names"], fontsize=8)
        for i in range(n_cls):
            for j in range(n_cls):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8 if n_cls > 5 else 11,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title("Confusion matrix (test set)")
        fig.tight_layout()
        show(fig)
    with rep_col:
        prec = np.divide(np.diag(cm), cm.sum(0), out=np.zeros(n_cls), where=cm.sum(0) > 0)
        rec = np.divide(np.diag(cm), cm.sum(1), out=np.zeros(n_cls), where=cm.sum(1) > 0)
        f1s = np.divide(2 * prec * rec, prec + rec, out=np.zeros(n_cls), where=(prec + rec) > 0)
        rep = pd.DataFrame({"class": d["class_names"], "precision": prec, "recall": rec, "f1": f1s, "support": cm.sum(1)})
        st.dataframe(rep.style.format({"precision": "{:.3f}", "recall": "{:.3f}", "f1": "{:.3f}"}), hide_index=True)
        st.caption("Rows of the matrix = true class, columns = predicted class. The diagonal holds the correct predictions.")

    st.subheader("Run a prediction")
    mode = st.radio("Input", ["A sample from the test set", "Type my own feature values"], horizontal=True, key="s4_mode")
    if mode == "A sample from the test set":
        idx = st.slider("Test sample", 0, len(d["y_test"]) - 1, 0, key="s4_idx")
        x_raw = d["X_test_raw"][idx]
        true_lbl = d["class_names"][d["y_test"][idx]]
    else:
        base = pd.DataFrame([d["scaler"].mean_], columns=d["feature_names"]).round(3)
        edited = st.data_editor(base, hide_index=True, key=f"s4_editor_{R['d']['name']}")
        x_raw = edited.iloc[0].to_numpy(dtype=float)
        true_lbl = None
    probs = model4.predict_proba(d["scaler"].transform(x_raw.reshape(1, -1)))[0]
    p_col, i_col = st.columns([1, 1])
    with p_col:
        st.metric("Predicted class", d["class_names"][int(probs.argmax())], f"{probs.max():.1%} confidence")
        if true_lbl is not None:
            ok = true_lbl == d["class_names"][int(probs.argmax())]
            st.write(f"True class: **{true_lbl}** {'✅' if ok else '❌'}")
        fig, ax = plt.subplots(figsize=(5, 2.6 + 0.12 * n_cls))
        ax.barh(d["class_names"], probs, color=[C_VAL if i == probs.argmax() else "#aaaaaa" for i in range(n_cls)])
        ax.set_xlim(0, 1); ax.set_xlabel("probability"); ax.invert_yaxis()
        fig.tight_layout()
        show(fig)
    with i_col:
        if d["name"] == "digits":
            fig, ax = plt.subplots(figsize=(2.8, 2.8))
            ax.imshow(x_raw.reshape(8, 8), cmap="gray_r"); ax.axis("off"); ax.set_title("Input image (8×8)")
            show(fig)

st.divider()
st.caption("Built with NumPy · Streamlit · Matplotlib.  Source: nn_core.py (network), data.py (datasets), app.py (this interface).")
