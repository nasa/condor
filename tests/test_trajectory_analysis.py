import numpy as np
import pytest
from scipy import linalg

import condor as co
from condor.backend import operators as ops


def test_t0():
    class TimeDependent(co.ODESystem):
        sint = state()
        dot[sint] = ops.cos(t)

    class Sim(TimeDependent.TrajectoryAnalysis):
        t0 = parameter()
        tf = ops.pi
        initial[sint] = parameter(name="initial_sint")

        class Options:
            atol = 1e-15
            rtol = 1e-15

    sim0 = Sim(t0=0, initial_sint=0)
    sim1 = Sim(t0=ops.pi / 2, initial_sint=1)
    assert np.isclose(sim0.sint[-1], sim1.sint[-1])

    assert sim0.t0 == sim0.t[0]
    assert sim0.tf == sim0.t[-1]

    assert sim1.t0 == sim1.t[0]
    assert sim1.tf == sim1.t[-1]


def test_vector_output():
    class DblInt(co.ODESystem):
        pos = state(shape=2)
        vel = state(shape=2)
        Kp = parameter(shape=(2, 2))
        Kv = parameter(shape=(2, 2))
        dot[pos] = vel
        dot[vel] = Kp @ pos + Kv @ vel
        initial[pos] = parameter(shape=2, name="initial_pos")
        initial[vel] = parameter(shape=2, name="initial_vel")

    class Transfer(DblInt.TrajectoryAnalysis):
        final_pos = trajectory_output(pos)
        tf = 100.0

    class TestEval(co.ExplicitSystem):
        initial_pos = input(shape=2)
        initial_vel = input(shape=2)
        Kp = input(shape=(2, 2))
        Kv = input(shape=(2, 2))

        sim_out = Transfer(**input)

        output.final_pos = sim_out.final_pos
        output.final_pos_jac = ops.jacobian(final_pos, sim_out.parameter.flatten())

    TestEval(initial_pos=[1, 2], initial_vel=[1, 3], Kp=np.eye(2), Kv=np.eye(2))


def test_ct_lqr():
    # continuous-time LQR

    class DblInt(co.ODESystem):
        A = np.array([[0.0, 1.0], [0.0, 0.0]])
        B = np.array([[0.0], [1.0]])

        K = parameter(shape=(1, B.shape[0]))

        x = state(shape=A.shape[0])
        dynamic_output.u = -K @ x

        dot[x] = A @ x + B @ u

    class DblIntLQR(DblInt.TrajectoryAnalysis):
        initial[x] = [1.0, 0.1]
        Q = np.eye(2)
        R = np.eye(1)
        tf = 32.0
        u = dynamic_output.u
        cost = trajectory_output(integrand=(x.T @ Q @ x + u.T @ R @ u) / 2)

        class Options:
            state_rtol = 1e-8
            adjoint_rtol = 1e-8

    class CtOptLQR(co.OptimizationProblem):
        K = variable(shape=DblIntLQR.K.shape)
        sim = DblIntLQR(K)
        objective = sim.cost

        class Options:
            exact_hessian = False
            __implementation__ = co.implementations.ScipyCG

    lqr_sol = CtOptLQR()

    s = linalg.solve_continuous_are(DblInt.A, DblInt.B, DblIntLQR.Q, DblIntLQR.R)
    k = linalg.solve(DblIntLQR.R, DblInt.B.T @ s)

    lqr_are = DblIntLQR(k)

    assert lqr_sol._stats.success
    np.testing.assert_allclose(lqr_are.cost, lqr_sol.objective)
    np.testing.assert_allclose(k, lqr_sol.K, rtol=1e-4)


@pytest.mark.skip(reason="Need to fix LTI function")
def test_sp_lqr():
    # sampled LQR
    dblint_a = np.array([[0, 1], [0, 0]])
    dblint_b = np.array([[0], [1]])
    dt = 0.5

    DblIntSampled = co.LTI(  # noqa: N806
        a=dblint_a, b=dblint_b, name="DblIntSampled", dt=dt
    )

    class DblIntSampledLQR(DblIntSampled.TrajectoryAnalysis):
        initial[x] = [1.0, 0.1]
        # initial[u] = -k@initial[x]
        q = np.eye(2)
        r = np.eye(1)
        tf = 32.0  # 12 iters, 21 calls 1E-8 jac
        # tf = 16. # 9 iters, 20 calls, 1E-7
        cost = trajectory_output(integrand=(x.T @ q @ x + u.T @ r @ u) / 2)

        class Casadi(co.Options):
            adjoint_adaptive_max_step_size = False
            state_max_step_size = dt / 8
            adjoint_max_step_size = dt / 8

    class SampledOptLQR(co.OptimizationProblem):
        k = variable(shape=DblIntSampledLQR.k.shape)
        sim = DblIntSampledLQR(k)
        objective = sim.cost

        class Casadi(co.Options):
            exact_hessian = False

    # sim = DblIntSampledLQR([1.00842737, 0.05634044])

    sim = DblIntSampledLQR([0.0, 0.0])
    sim.implementation.callback.jac_callback(sim.implementation.callback.p, [])

    lqr_sol_samp = SampledOptLQR()

    # sampled_sim = DblIntSampledLQR([0., 0.])
    # sampled_sim.implementation.callback.jac_callback([0., 0.,], [0.])

    q = DblIntSampledLQR.q
    r = DblIntSampledLQR.r
    a = dblint_a
    b = dblint_b

    ad, bd = signal.cont2discrete((a, b, None, None), dt)[:2]
    s = linalg.solve_discrete_are(
        ad,
        bd,
        q,
        r,
    )
    k = linalg.solve(bd.T @ s @ bd + r, bd.T @ s @ ad)

    # sim = DblIntSampledLQR([1.00842737, 0.05634044])
    sim = DblIntSampledLQR(k)

    sim.implementation.callback.jac_callback(sim.implementation.callback.p, [])
    LTI_plot(sim)
    plt.show()

    # sim = DblIntSampledLQR([0., 0.])

    # sampled_sim = DblIntSampledLQR([0., 0.])
    # sampled_sim.implementation.callback.jac_callback([0., 0.,], [0.])

    sampled_sim = DblIntSampledLQR(k)
    jac_cb = sampled_sim.implementation.callback.jac_callback
    jac_cb(k, [0.0])

    assert lqr_sol_samp._stats.success
    print(lqr_sol_samp._stats)
    print(lqr_sol_samp.objective < sampled_sim.cost)
    print(lqr_sol_samp.objective, sampled_sim.cost)
    print("      ARE sol:", k, "\niterative sol:", lqr_sol_samp.k)


def test_time_switched():
    # optimal transfer time with time-based events

    class DblInt(co.ODESystem):
        a = np.array([[0, 1], [0, 0]])
        b = np.array([[0], [1]])

        x = state(shape=a.shape[0])
        mode = state()
        pos_at_switch = state()

        t1 = parameter()
        t2 = parameter()
        u = modal()

        dot[x] = a @ x + b * u

    class Accel(DblInt.Mode):
        condition = mode == 0
        action[u] = 1.0

    class Switch(DblInt.Event):
        at_time = t1
        update[mode] = 1
        # TODO should it be possible to add a state here?
        # pos_at_switch = state()
        update[pos_at_switch] = x[0]

    class Decel(DblInt.Mode):
        condition = mode == 1
        action[u] = -1.0

    class Terminate(DblInt.Event):
        at_time = t2 + t1
        terminate = True

    class Transfer(DblInt.TrajectoryAnalysis):
        initial[x] = [-9.0, 0.0]
        q = np.eye(2)
        cost = trajectory_output((x.T @ q @ x) / 2)

        class Casadi(co.Options):
            state_adaptive_max_step_size = 4

    class MinimumTime(co.OptimizationProblem):
        t1 = variable(lower_bound=0)
        t2 = variable(lower_bound=0)
        transfer = Transfer(t1, t2)
        objective = transfer.cost

        class Options:
            exact_hessian = False
            __implementation__ = co.implementations.ScipyCG

    MinimumTime.set_initial(t1=2.163165480675697, t2=4.361971866705403)
    opt = MinimumTime()

    assert opt._stats.success
    np.testing.assert_allclose(opt.t1, 3.0, rtol=1e-5)
    np.testing.assert_allclose(opt.t2, 3.0, rtol=1e-5)

    class AccelerateTransfer(DblInt.TrajectoryAnalysis, exclude_events=[Switch]):
        initial[x] = [-9.0, 0.0]
        q = np.eye(2)
        cost = trajectory_output((x.T @ q @ x) / 2)

        class Casadi(co.Options):
            state_adaptive_max_step_size = 4

    sim_accel = AccelerateTransfer(**opt.transfer.parameter.asdict())

    assert (
        sim_accel._res.e[0].rootsfound.size
        == opt.transfer._res.e[0].rootsfound.size - 1
    )


def test_state_switched():
    # optimal transfer time with state-based events

    class DblInt(co.ODESystem):
        a = np.array([[0, 1], [0, 0]])
        b = np.array([[0], [1]])

        x = state(shape=a.shape[0])

        mode = state()

        p1 = parameter()
        p2 = parameter()

        u = modal()

        dot[x] = a @ x + b * u

    class Accel(DblInt.Mode):
        condition = mode == 0
        action[u] = 1.0

    class Switch(DblInt.Event):
        function = x[0] - p1
        update[mode] = 1

    class Decel(DblInt.Mode):
        condition = mode == 1
        action[u] = -1.0

    class Terminate(DblInt.Event):
        function = x[0] - p2
        terminate = True

    class Transfer(DblInt.TrajectoryAnalysis):
        initial[x] = [-9.0, 0.0]
        xd = [1.0, 2.0]
        q = np.eye(2)
        cost = trajectory_output(((x - xd).T @ (x - xd)) / 2)
        tf = 20.0

        class Options:
            state_max_step_size = 0.25
            state_atol = 1e-15
            state_rtol = 1e-12
            adjoint_atol = 1e-15
            adjoint_rtol = 1e-12

    class MinimumTime(co.OptimizationProblem):
        p1 = variable()
        p2 = variable()
        sim = Transfer(p1, p2)
        objective = sim.cost

        class Options:
            exact_hessian = False
            __implementation__ = co.implementations.ScipyCG

    MinimumTime.set_initial(p1=-4, p2=-1)

    opt = MinimumTime()

    assert opt._stats.success
    np.testing.assert_allclose(opt.p1, -3, rtol=1e-5)
    np.testing.assert_allclose(opt.p2, 1, rtol=1e-5)


@pytest.fixture
def mass_spring_ode():
    class MassSpring(co.ODESystem):
        x = state()
        v = state()
        wn = parameter()
        u = modal()
        dot[x] = v
        dot[v] = u - wn**2 * x
        initial[x] = 1

        dynamic_output.specific_energy = 0.5 * wn**2 * x**2 + 0.5 * v**2

    return MassSpring


def test_event_state_to_mode(mass_spring_ode):
    # verify you can reference a state created in an event from a mode

    class Event(mass_spring_ode.Event):
        function = v
        count = state(name="count_")
        update[count] = count + 1

    class Mode(mass_spring_ode.Mode):
        condition = Event.count > 0
        action[u] = 1

    class Sim(mass_spring_ode.TrajectoryAnalysis):
        total_count = trajectory_output(Event.count)
        tf = 10


def test_mode_param_to_mode(mass_spring_ode):
    # verify you can reference a parameter created in a mode in another mode

    class ModeA(mass_spring_ode.Mode):
        condition = v > 0
        u_hold = parameter()
        action[u] = u_hold

    class ModeB(mass_spring_ode.Mode):
        condition = 1
        action[u] = ModeA.u_hold

    class Sim(mass_spring_ode.TrajectoryAnalysis):
        tf = 10

    Sim(wn=10, u_hold=0.8)


def test_file_io(mass_spring_ode, tmp_path):
    class Ev(mass_spring_ode.Event):
        function = x

    class Sim(mass_spring_ode.TrajectoryAnalysis):
        tf = 10

    sim = Sim(wn=1)

    fp1 = tmp_path / "sim.npz"
    sim.to_file(fp1)
    sim_from_file = Sim.from_file(fp1)
    assert len(sim_from_file._res.e) > 1

    fp2 = tmp_path / "sim_no_events.npz"
    sim_resamp = sim.resample(0.1, include_events=False)
    sim_resamp.to_file(fp2)
    sim_resamp_from_file = Sim.from_file(fp2)
    assert len(sim_resamp_from_file._res.e) == 0


def make_resample_sim(tf_, e_times=None, add_output=False):
    class MassSpring(co.ODESystem):
        x = state()
        v = state()
        wn = parameter()

        dot[x] = v
        dot[v] = wn**2 * x

        initial[x] = 1

        if add_output:
            dynamic_output.ke = 0.5 * v**2

    if e_times:
        for e in e_times:

            class Ev(MassSpring.Event):
                at_time = e

    class Sim(MassSpring.TrajectoryAnalysis):
        tf = tf_

    sim = Sim(wn=8.0)
    return sim


def test_resample_no_events():
    sim = make_resample_sim(1.0, add_output=False)

    simd = sim.resample(0.2, include_events=False)
    np.testing.assert_allclose(
        simd.t,
        [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        rtol=1e-12,
        atol=1e-12,
    )

    # include_events doubles t0 and tf
    simd2 = sim.resample(0.2, include_events=True)
    np.testing.assert_allclose(
        simd2.t,
        [0.0, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.0],
        rtol=1e-12,
        atol=1e-12,
    )

    assert simd._res.y == []


@pytest.mark.parametrize("add_output", [False, True])
def test_resample_with_events(add_output):
    # cases:
    #   - no samples between two events
    #   - sample coincides exactly with event

    e_times = [0.05, 0.06, 0.3, 0.4]
    sim = make_resample_sim(1.0, e_times=e_times, add_output=add_output)

    simd = sim.resample(0.2, include_events=False)
    np.testing.assert_allclose(
        simd.t,
        [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        rtol=1e-12,
        atol=1e-12,
    )
    if add_output:
        assert simd.ke.size == simd.t.size
    else:
        assert simd._res.y == []

    simd = sim.resample(0.2, include_events=True, include_output=add_output)
    np.testing.assert_allclose(
        simd.t,
        [0.0, 0.0, 0.05, 0.05, 0.06, 0.06, 0.2, 0.3, 0.3, 0.4, 0.4, 0.6, 0.8, 1.0, 1.0],
        rtol=1e-12,
        atol=1e-12,
    )
    if add_output:
        assert simd.ke.size == simd.t.size
    else:
        assert simd._res.y == []


def test_resample_nonsampled_tf():
    sim = make_resample_sim(1.1, add_output=False)
    simd = sim.resample(0.2, include_events=False)
    np.testing.assert_allclose(
        simd.t,
        [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        rtol=1e-12,
        atol=1e-12,
    )

    tf = 1.0 + 1e-8
    sim = make_resample_sim(tf, e_times=[0.5])
    simd = sim.resample(0.2, include_events=True)
    np.testing.assert_allclose(
        simd.t,
        [0.0, 0.0, 0.2, 0.4, 0.5, 0.5, 0.6, 0.8, 1.0, tf, tf],
        rtol=1e-12,
        atol=1e-12,
    )


def test_resample_single_state():
    class ODE(co.ODESystem):
        a = parameter()
        x = state()
        dot[x] = -a * x

    class Sim(ODE.TrajectoryAnalysis):
        tf = 10.0
        initial[x] = 1

    sim = Sim(a=0.5)

    sim_resamp = sim.resample(1.0, include_events=False)
    assert sim_resamp._res.x.shape == (11, 1)
    assert sim_resamp._res.e == []

    sim_resamp_events = sim.resample(1.0, include_events=True)
    assert sim_resamp_events._res.x.shape == (13, 1)
    assert len(sim_resamp_events._res.e) == 2


def test_resample_separate_events(mass_spring_ode):
    class Sim(mass_spring_ode.TrajectoryAnalysis):
        tf = 1

        class Options:
            separate_events = True

    sim = Sim(wn=10)

    with pytest.raises(NotImplementedError):
        sim.resample(0.1)


def test_resample_no_impl(mass_spring_ode):
    # mock pickle dump/load (as in multiprocessing) by deleting implementation
    class Sim(mass_spring_ode.TrajectoryAnalysis):
        tf = 10

    sim = Sim(wn=10)
    del sim.implementation

    with pytest.warns(UserWarning, match="include_output"):
        sim.resample(0.5, include_output=True)


def test_resample_check_tplus(mass_spring_ode):
    # check that resample with include_events=False and a coincident event take from t+
    # strategy is to create an event exactly coincident with a sample time and update
    # the state to switch signs, check that the sample at the event has the changed sign

    class Ev(mass_spring_ode.Event):
        at_time = 0.5
        update[x] = -1

    class Sim(mass_spring_ode.TrajectoryAnalysis):
        tf = 1

    sim = Sim(wn=1)
    simd = sim.resample(0.1, include_events=False)
    assert all(simd.x[simd.t < 0.45] > 0)
    assert all(simd.x[simd.t > 0.45] < 0)


def test_short_event_segment_sgm_gradient_and_optimization():
    # Reproducer for Issue #48: when an event occurs very close to t0 (or another
    # event), adaptive integrators take <4 steps on that segment, which previously
    # crashed SweepingGradientMethod's cubic make_interp_spline call.
    x0 = np.array([1.0, -0.5])
    burn_dir = np.array([[0.5], [-0.25]])

    class ShortSegmentODE(co.ODESystem):
        x = state(shape=2)
        tig = parameter()
        gain = parameter()
        dot[x] = gain * x

    class ImpulsiveBurn(ShortSegmentODE.Event):
        at_time = tig
        update[x] = x + burn_dir * gain

    class BurnSim(ShortSegmentODE.TrajectoryAnalysis):
        initial[x] = x0
        tf = 1.0
        cost = trajectory_output(terminal_term=x[0] ** 2 + x[1] ** 2)

        class Options:
            atol = 1e-13
            rtol = 1e-11

    class GradCheck(co.ExplicitSystem):
        tig = input()
        gain = input()
        sim = BurnSim(tig=tig, gain=gain)
        output.cost = sim.cost
        output.jac = ops.jacobian(cost, sim.parameter.flatten())

    tig_val = 1e-8
    gain_val = 0.4
    sim_short = BurnSim(tig=tig_val, gain=gain_val)
    # Segment [0, tig] takes a single ODE step (2 knot points < 4).
    assert sim_short._res.e[1].index - sim_short._res.e[0].index < 4

    grad_eval = GradCheck(tig=tig_val, gain=gain_val)

    # Closed-form solution: x(1) = exp(g) * x0 + exp(g * (1 - tig)) * (d * g)
    d = burn_dir.reshape(-1)
    exp_g = np.exp(gain_val)
    exp_rem = np.exp(gain_val * (1.0 - tig_val))
    x_tf = exp_g * x0 + exp_rem * d * gain_val
    dx_dtig = -gain_val * exp_rem * d * gain_val
    dx_dgain = exp_g * x0 + exp_rem * d * (1.0 + gain_val * (1.0 - tig_val))
    expected_jac = np.array([[2.0 * (x_tf @ dx_dtig), 2.0 * (x_tf @ dx_dgain)]])

    np.testing.assert_allclose(grad_eval.jac, expected_jac, rtol=1e-7, atol=1e-8)

    # Driving tig onto its 0.0 lower bound mirrors orbital_1.py's constrained burn run.
    class MaximizeTerminalEnergy(co.OptimizationProblem):
        tig = variable(initializer=0.2, lower_bound=0.0, upper_bound=0.8)
        sim = BurnSim(tig=tig, gain=gain_val)
        objective = -sim.cost

        class Options:
            exact_hessian = False
            print_level = 0

    opt = MaximizeTerminalEnergy()
    assert opt._stats["success"]
    np.testing.assert_allclose(opt.tig, 0.0, atol=1e-6)


def test_adaptive_min_steps_not_overwritten():
    class Decay(co.ODESystem):
        x = state(shape=2)
        dot[x] = -x
        initial[x] = [1.0, 2.0]

    class ShortSpanSim(Decay.TrajectoryAnalysis):
        tf = 1e-8

        class Options:
            adaptive_min_steps = 6

    sim = ShortSpanSim()
    # Number of integration steps on the single segment [0, tf] is (idx1 - idx0 - 1).
    num_steps = sim._res.e[-1].index - sim._res.e[0].index - 1
    assert num_steps >= 6
