r"""Flange of :class:`.BladeStiff2D` connected to the face of the base

Verified, for the option ``face='lower'`` of :class:`.BladeStiff2D`:

- the rigid-body motions of a free bay that the approximation functions
  represent exactly give no energy: the translations and, on a flat bay,
  the rotation about `x`; on a curved bay the translation along the axis
  and the rotation about it, for the Sanders and the Donnell stiffener
  models (Sanders-Koiter kinematics at the face by default), with and
  without base, the root of the flange being at the face, `z_f = -(h/2 +
  h_b)` or `-h/2`; the same motions with the flange root at the middle
  surface give the energy of the offset `z_f`;
- with ``kinematics='model'`` the Donnell model on a curved bay issues a
  ``UserWarning`` and the rotation about the axis gives the energy of the
  residuals `-z_f \alpha` of `v(z_f) = w_f` and `\alpha` of the rotation;
- the bay without base equals a :class:`.MultiDomain` model of the same
  skin and flange connected with ``'BFycte'`` and ``face='lower'``: with
  the penalty method the stiffness matrices agree to round-off, and with
  the null-space method the lowest frequencies agree within the
  convergence of the two models, on a flat bay and on a curved bay;
- ``face=None``, the default, gives the matrix of the kernels of the model
  at the middle surface, and the options are kept by
  :meth:`.StiffPanelBay.save` and :func:`.load`;
- invalid values of ``face`` and ``kinematics`` raise ``ValueError``.

"""
import warnings

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss
from structsolve import freq

from panels.bardell import calc_vec_f
from panels.multidomain import MultiDomain
from panels.shell import Shell
from panels.stiffpanelbay import StiffPanelBay

E, NU, RHO = 70.e9, 0.3, 2700.
LAM = (E, E, NU, E/(2*(1 + NU)), E/(2*(1 + NU)), E/(2*(1 + NU)))
A, B, R = 0.4, 0.2, 0.5
H, HB, BB, BF, TF = 2.e-3, 1.5e-3, 0.03, 0.03, 2.e-3
YS = 0.1
KEYS = ('u', 'ur', 'v', 'vr', 'w', 'wr')
FIELDS = ('u', 'v', 'w')


def _flags(obj, edges, flags):
    for e in edges:
        for k, f in zip(KEYS, flags):
            setattr(obj, e + k, f)


def _bay(r=None, model=None, base=False, face='lower', kinematics=None,
         x_flags=None, m=6, n=6, mf=6, nf=5):
    r"""Bay of two panels and a :class:`.BladeStiff2D` at `y_s`, all edges
    free or, with ``x_flags``, those flags at the ends `x = 0, a` and the
    edges `y = 0, b` free"""
    bay = StiffPanelBay()
    bay.a, bay.b, bay.r = A, B, r
    bay.stack = [0.]
    bay.plyt = H
    bay.laminaprop = LAM
    bay.rho = RHO
    bay.m, bay.n = m, n
    bay.model = 'plate_clpt_donnell' if r is None else 'cylshell_clpt_sanders'
    _flags(bay, ('x1', 'x2', 'y1', 'y2'), (1.,)*6)
    if x_flags is not None:
        _flags(bay, ('x1', 'x2'), x_flags)
    bay.add_panel(0, YS)
    bay.add_panel(YS, B)
    kw = dict(bb=BB, bstack=[0.], bplyt=HB, blaminaprop=LAM) if base else {}
    s = bay.add_bladestiff2d(ys=YS, bf=BF, fstack=[0.], fplyt=TF,
                             flaminaprop=LAM, mf=mf, nf=nf, model=model,
                             face=face, kinematics=kinematics, **kw)
    return bay, s


def _fit(nterms, flags, func, npts=None):
    r"""Coefficients of ``nterms`` Bardell functions with ``flags`` fitted
    to ``func(xi)`` at Gauss-Legendre points"""
    xis = leggauss(npts or 2*nterms)[0]
    F = np.array([calc_vec_f(xi, *flags)[:nterms] for xi in xis])
    values = func(xis)
    c = np.linalg.lstsq(F, values, rcond=None)[0]
    assert np.allclose(F @ c, values, rtol=0,
                       atol=1e-12*max(1., abs(values).max()))
    return c


def _field(c, row0, m, n, field, fx, fy):
    r"""Writes into ``c`` the Ritz constants of ``field`` of a domain of
    ``m`` by ``n`` free terms equal to ``fx(xi) fy(eta)``"""
    free = (1., 1., 1., 1.)
    cx, cy = _fit(m, free, fx), _fit(n, free, fy)
    for j in range(n):
        for i in range(m):
            c[row0 + 3*(j*m + i) + FIELDS.index(field)] += cx[i]*cy[j]


def _energy(bay, s, motion, zroot):
    r"""Energy `c^T K c/2` of the bay for a rigid ``motion`` of the skin and
    of the flange, the root of the flange at ``zroot``"""
    size = bay.get_size()
    c = np.zeros(size)
    m, n = bay.m, bay.n
    mf, nf = s.flange.m, s.flange.n
    col0 = 3*m*n
    one = lambda xi: np.ones_like(xi)
    eta_s = 2*YS/B - 1
    y = lambda eta: (eta + 1)*B/2
    yf = lambda eta: (eta + 1)*BF/2
    if motion == 'u':
        _field(c, 0, m, n, 'u', one, one)
        _field(c, col0, mf, nf, 'u', one, one)
    elif motion == 'v':
        # translation along y of the skin, normal to the flange
        _field(c, 0, m, n, 'v', one, one)
        _field(c, col0, mf, nf, 'w', one, one)
    elif motion == 'w':
        # translation along z of the skin, -v_f of the flange
        _field(c, 0, m, n, 'w', one, one)
        _field(c, col0, mf, nf, 'v', one, lambda eta: -np.ones_like(eta))
    elif motion == 'rotx':
        # flat bay, rotation 1 about x through (y, z) = (YS, 0): w = y - YS,
        # v = 0 at z = 0; flange point at z = zroot - yf: w_f = d_Y = -z,
        # v_f = -d_Z = -(YS - YS) = 0
        _field(c, 0, m, n, 'w', one, lambda eta: y(eta) - YS)
        _field(c, col0, mf, nf, 'w', one, lambda eta: yf(eta) - zroot)
    elif motion == 'axis':
        # cylinder, rotation 1 about its axis: v = R, w_f = R + zroot - yf
        _field(c, 0, m, n, 'v', one, lambda eta: R*np.ones_like(eta))
        _field(c, col0, mf, nf, 'w', one, lambda eta: R + zroot - yf(eta))
    K = bay.calc_kC(silent=True)
    return 0.5*c @ (K @ c)


def _zf(base):
    return -(H/2 + HB) if base else -H/2


FLAT = [(None, None, base) for base in (False, True)]
CURVED = [(R, model, base) for model in ('bladestiff2d_clt_sanders',
                                         'bladestiff2d_clt_donnell')
          for base in (False, True)]


@pytest.mark.parametrize('r, model, base', FLAT + CURVED)
def test_rigid_body_motions(r, model, base):
    r"""Rigid motions of a free bay give no energy with the flange root at
    the face, and the energy of the offset `z_f` with the flange root at
    the middle surface"""
    bay, s = _bay(r, model, base)
    assert s.face == 'lower'
    zf = _zf(base)
    assert np.isclose(s._face_geometry()[0], zf, rtol=1e-14)
    motions = ('u', 'v', 'w', 'rotx') if r is None else ('u', 'axis')
    for motion in motions:
        U = _energy(bay, s, motion, zf)
        if motion in ('rotx', 'axis'):
            bay0, s0 = _bay(r, model, base, face=None)
            U0 = _energy(bay0, s0, motion, zf)
            # the connection at the middle surface sees the offset z_f
            assert U0 > 1e-3
            assert abs(U) <= 1e-9*U0
        else:
            assert abs(U) <= 1e-9*E*H*A


def test_donnell_model_kinematics():
    r"""``kinematics='model'`` with the Donnell model on a curved bay: a
    ``UserWarning`` and, for the rotation `\alpha = 1` about the axis, the
    energy `a (k_t z_f^2 + k_r)/2` of the residuals `-z_f` and `1`"""
    from panels.multidomain.connections import calc_kt_kr
    for base in (False, True):
        bay, s = _bay(R, 'bladestiff2d_clt_donnell', base, kinematics='model')
        with pytest.warns(UserWarning, match="kinematics='model'"):
            U = _energy(bay, s, 'axis', _zf(base))
        kt, kr = calc_kt_kr(s.base if base else s.panel1, s.flange, 'ycte')
        zf = _zf(base)
        assert np.isclose(U, A*(kt*zf**2 + kr)/2, rtol=1e-6)
    # with the Sanders model, 'model' is the Sanders-Koiter kinematics
    bay, s = _bay(R, 'bladestiff2d_clt_sanders', True, kinematics='model')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        K = bay.calc_kC(silent=True).toarray()
    bay0, s0 = _bay(R, 'bladestiff2d_clt_sanders', True)
    assert np.array_equal(K, bay0.calc_kC(silent=True).toarray())


SKIN_X = (1., 1., 0., 1., 0., 1.)


def _pair(r, conn_method, m=6, n=6, mf=6, nf=5):
    r"""Bay without base, ends with `v = w = 0`, and the :class:`.MultiDomain`
    model of its skin (one domain) and flange (one domain) connected with
    ``'BFycte'`` at the lower face of the skin"""
    bay, s = _bay(r, None, False, x_flags=SKIN_X, m=m, n=n, mf=mf, nf=nf)
    model = 'plate_clpt_donnell' if r is None else 'cylshell_clpt_sanders'
    assert bay.panels[0].model == model
    skin = Shell(group='skin', x0=0., y0=0., a=A, b=B, r=r, m=m, n=n, plyt=H,
                 stack=[0.], laminaprop=LAM, rho=RHO, model=model)
    blade = Shell(group='blade', x0=0., y0=YS, a=A, b=BF, m=mf, n=nf,
                  plyt=TF, stack=[0.], laminaprop=LAM, rho=RHO,
                  model='plate_clpt_donnell')
    _flags(skin, ('x1', 'x2', 'y1', 'y2'), (1.,)*6)
    _flags(skin, ('x1', 'x2'), SKIN_X)
    _flags(blade, ('x1', 'x2', 'y1', 'y2'), (1.,)*6)
    # the flags of the flange of the bay, u_f from u, v_f from w, w_f from v
    for e in ('x1', 'x2'):
        for k in ('u', 'ur', 'v', 'vr', 'w', 'wr'):
            setattr(blade, e + k, getattr(s.flange, e + k))
    assert (blade.x1v, blade.x1w) == (SKIN_X[4], SKIN_X[2])
    conn = [dict(p1=skin, p2=blade, func='BFycte', ycte1=YS, ycte2=0.,
                 face='lower')]
    md = MultiDomain([skin, blade], conn, conn_method=conn_method)
    return bay, s, md


@pytest.mark.parametrize('r', [None, R])
def test_multidomain_penalty_same_matrix(r):
    r"""Bay without base and :class:`.MultiDomain` with ``'BFycte'`` at the
    lower face, penalty method: the same stiffness matrix to round-off"""
    bay, s, md = _pair(r, 'penalty')
    Kb = bay.calc_kC(silent=True).toarray()
    Km = md.calc_kC(silent=True).toarray()
    assert Kb.shape == Km.shape
    assert np.abs(Kb - Km).max() <= 1e-12*np.abs(Kb).max()
    Mb = bay.calc_kM(silent=True).toarray()
    Mm = md.calc_kM(silent=True).toarray()
    assert np.abs(Mb - Mm).max() <= 1e-12*np.abs(Mb).max()


def _freqs(K, M, num=5):
    r"""The ``num`` lowest frequencies above 1 Hz, the rigid axial
    translation excluded"""
    eigvals, _ = freq(K, M, silent=True, num_eigvalues=num + 2)
    f = np.sort(np.sqrt(np.abs(eigvals.real)))/(2*np.pi)
    return f[f > 1.][:num]


@pytest.mark.parametrize('r', [None, R])
def test_multidomain_null_space_frequencies(r):
    r"""Bay without base (penalty) and :class:`.MultiDomain` with
    ``'BFycte'`` at the lower face (null space): the five lowest frequencies
    within 0.1 %"""
    bay, s, md = _pair(r, 'null-space', m=8, n=8, mf=8, nf=5)
    fb = _freqs(bay.calc_kC(silent=True), bay.calc_kM(silent=True))
    fm = _freqs(md.reduce(md.calc_kC(silent=True)),
                md.reduce(md.calc_kM(silent=True)))
    assert np.allclose(fb, fm, rtol=1e-3)


@pytest.mark.parametrize('r, model, base', FLAT + CURVED)
def test_default_is_middle_surface(r, model, base):
    r"""``face=None`` gives the kernels of the model at the middle surface;
    ``face='lower'`` changes the matrix"""
    bay, s = _bay(r, model, base, face=None)
    assert s.face is None and s.kinematics is None
    size = bay.get_size()
    s.calc_kC(size=size, row0=3*bay.m*bay.n, col0=3*bay.m*bay.n,
              silent=True)
    K0 = s.kC.toarray()
    s.face = 'lower'
    s.calc_kC(size=size, row0=3*bay.m*bay.n, col0=3*bay.m*bay.n,
              silent=True)
    assert np.abs(s.kC.toarray() - K0).max() > 1e-6*np.abs(K0).max()
    if s.model == 'bladestiff2d_clt_donnell' and r is None:
        # the default against the kernels of the model called directly
        s.face = None
        s.calc_kC(size=size, row0=3*bay.m*bay.n, col0=3*bay.m*bay.n,
                  silent=True)
        assert np.array_equal(s.kC.toarray(), K0)


def test_save_load(tmp_path):
    r"""The options ``face`` and ``kinematics`` are saved and loaded"""
    from panels.stiffpanelbay import load
    bay, s = _bay(R, 'bladestiff2d_clt_donnell', True, kinematics='model')
    path = str(tmp_path / 'bay')
    bay.save(path)
    bay2 = load(path)
    s2 = bay2.bladestiff2ds[0]
    assert s2.face == 'lower' and s2.kinematics == 'model'
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        K = bay.calc_kC(silent=True).toarray()
        K2 = bay2.calc_kC(silent=True).toarray()
    assert np.array_equal(K, K2)


@pytest.mark.parametrize('face, kinematics, match', [
    ('upper', None, 'negative z'),
    ('inner', None, "'lower' or None"),
    (None, 'sanders', "requires the option 'face'"),
    ('lower', 'donnell', 'must be one of'),
    ])
def test_invalid_options(face, kinematics, match):
    with pytest.raises(ValueError, match=match):
        _bay(R, None, True, face=face, kinematics=kinematics)
