# Paper's Method

## Key Contribution

The paper introduces bi-predictability, a bounded information-theoretic measure of agent-environment coupling, and an Information Digital Twin (IDT) monitor that computes it online from the `(S, A, S')` interaction stream.

## Approach

The IDT records current observations, actions, and next observations from a frozen RL policy. Continuous variables are z-score normalized from a nominal calibration period, discretized into three bins, grouped by HalfCheetah body part, and converted into empirical joint distributions over sliding windows.

For each window, the monitor computes base-2 entropies, `MI(S,A;S')`, forward uncertainty `Hf = H(S'|S,A)`, backward uncertainty `Hb = H(S,A|S')`, predictive asymmetry `delta_h = Hf - Hb`, and `P = MI(S,A;S') / (H(S)+H(A)+H(S'))`. It calibrates each channel on nominal windows and flags a perturbation when any channel crosses a `±3σ` threshold. The union of `P`, `Hf`, `Hb`, and `delta_h` is the proposed detector.

## Main Claims

The primary claim is that IDT monitoring detects more deployment perturbations than reward monitoring and does so with lower latency, without requiring reward access. Secondary claims are that trained agents have stable nominal bi-predictability below the classical 0.5 bound and that the four diagnostic channels are complementary.
