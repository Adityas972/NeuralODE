# Neural ODE vs Hamiltonian Neural Network
### Learning Double Pendulum Dynamics

A follow-up to [this experiment](link-to-previous) where a vanilla neural ODE failed to learn double pendulum dynamics. The hypothesis was that enforcing energy conservation structurally — via a Hamiltonian Neural Network — would fix the failure. The results are more nuanced than that.

![results](gg1.png)

---

## What changed

The vanilla neural ODE learns the vector field f(y) directly where dy/dt = f(y). It has no physics bias and nothing stops it from outputting dynamics that violate energy conservation.

The Hamiltonian Neural Network instead learns a scalar function H(q, p), then derives dynamics from it via Hamilton's equations:

```
dq/dt =  ∂H/∂p
dp/dt = -∂H/∂q
```

Because of the antisymmetry of Hamilton's equations, dH/dt = ∂H/∂q · dq/dt + ∂H/∂p · dp/dt = 0 always. Energy conservation is structurally guaranteed — not learned, not approximate, just mathematically forced.

I also added curriculum training for the HNN: start on 0.75-second segments, extend the horizon gradually to the full 4 seconds. This avoids the chaotic gradient explosion that killed the first model.

---

## Results

```
                     Neural ODE      HNN
Parameters           199,684         198,913
Final train loss     10.3874         13.3471
Test MSE             4.6719          5.2995
RMSE at t=0.5s       1.5170          1.8132
RMSE at t=2.0s       2.9242          2.8350
Curriculum training  No              Yes
Energy conserved     No              By construction
```

---

## What the plots show

**Training loss** — The HNN loss clearly decreases across 500 epochs, dropping from ~20 to ~10 with a visible step change around epoch 300 when the curriculum extends to longer horizons. The Neural ODE loss stays flat and noisy the entire time. The curriculum training worked: the HNN learned *something*.

**Trajectory prediction** — Despite training better, the HNN's test MSE is slightly worse (5.30 vs 4.67). Both models fail to track the true trajectories past about 1 second. The Neural ODE predictions flatten near zero. The HNN predictions at least oscillate but drift linearly — wrong dynamics, different kind of wrong.

**Phase space** — True trajectories show the expected orbital structure. Neural ODE predictions collapse to tiny loops near the origin. HNN predictions drift off as straight lines. Neither captures the true attractor geometry.

**Energy drift** — This is the most interesting plot. The Neural ODE oscillates ±6J around the true energy, consistent with learning approximately correct but non-conservative dynamics. The HNN shows something different: one trajectory stays perfectly flat at ΔE = 0, but others drift monotonically up to +8J by t=4s.

---

## Why the HNN energy result is surprising

The HNN is guaranteed to conserve its learned Hamiltonian H(y). The energy drift plot measures something different: the true physical energy KE + PE. These are not the same thing.

The HNN converged to some function H(θ₁, θ₂, ω₁, ω₂) that it conserves exactly. But that function is not the true physical Hamiltonian of the double pendulum — it is whatever scalar the network converged to during training. When we evaluate KE + PE along the predicted trajectories, we are asking "does this trajectory conserve true physical energy?" The answer is no, because the HNN learned the wrong Hamiltonian.

This is a subtler failure mode than the vanilla Neural ODE. The architecture enforces a conservation law, but it does not enforce that the *right* conservation law is learned.

---

## What would actually work

**Provide the Hamiltonian structure explicitly.** For the double pendulum, the true Hamiltonian in (θ, p) coordinates is known analytically. You could parameterise the network to match the known functional form and only learn the unknown parts. This is sometimes called physics-informed machine learning — using neural networks to fill in gaps in known physics rather than learning from scratch.

**Work in canonical coordinates.** We used (θ₁, θ₂, ω₁, ω₂) as input, treating angular velocities ω as canonical momenta p. This is only correct when the mass matrix is the identity. For the double pendulum with the cross-inertia terms, the true canonical momenta p are different from ω. Working in the right coordinates would give the HNN a much easier learning target.

**Symplectic integrators.** Even with a correctly learned Hamiltonian, the numerical integrator (RK4) used here does not preserve the symplectic structure of Hamiltonian dynamics — it will introduce slow energy drift over long trajectories. Symplectic integrators like Störmer-Verlet are designed for this.

---

## Running it

```bash
pip install torchdiffeq torch numpy matplotlib scipy
python hnn_vs_node.py
```

Around 15 minutes on a Colab T4 GPU (trains both models sequentially).

---

## References

- Chen et al. (2018) — [Neural Ordinary Differential Equations](https://arxiv.org/abs/1806.07366)
- Greydanus et al. (2019) — [Hamiltonian Neural Networks](https://arxiv.org/abs/1906.01563)
- Cranmer et al. (2020) — [Lagrangian Neural Networks](https://arxiv.org/abs/2003.04630)
- Torchdiffeq — [github.com/rtqichen/torchdiffeq](https://github.com/rtqichen/torchdiffeq)
