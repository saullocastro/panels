.. _stiffened_panels:

Stiffened panels
================

``panels`` models stiffened panels in two ways:

- a :class:`.StiffPanelBay`, a skin with blade stiffeners
  :class:`.BladeStiff1D` or :class:`.BladeStiff2D` along `x`, whose skin
  panels and stiffener bases share the Ritz constants of the skin, a compact
  model for the global buckling, vibration and flutter of the bay;
- a :class:`.MultiDomain` assembly, in which the skin, the bases and the
  flanges are plate domains connected to each other, e.g. the panel with a
  T-stiffener of :mod:`panels.multidomain.tstiff2d_1stiff_compression`, see
  :ref:`multidomain_overview`, which also represents debonding defects
  between the skin and the base, following Castro and Donadon
  [castro2017Multidomain]_.


Stiffened panel bay
-------------------

The bay is a rectangular plate or cylindrical panel, `0 \le x \le a`, `0
\le y \le b`, with the attributes ``a``, ``b``, ``r``, ``model``, the
laminate (``stack``, ``plyt``, ``laminaprop``, ``rho``), the numbers of
terms ``m`` and ``n``, and the flags of the boundary conditions of its four
edges, see :ref:`boundary_conditions`, by default with `u`, `v` and their
slopes and `w` removed on all edges and the slopes of `w` free. Only the
models with 3 degrees of freedom per term, based on the classical laminated
plate theory, are supported.

The skin is divided along `y` into panels with
:meth:`.StiffPanelBay.add_panel`, each a :class:`.Shell` that spans the
whole bay with the approximation functions and the boundary conditions of
the bay, but is integrated only over its strip `y_1 \le y \le y_2`, see
:meth:`.Shell.integration_limits`; each panel may have its own laminate and
stress resultants ``Nxx``, ``Nyy``, ``Nxy``. The displacement field of the
skin is therefore continuous without any connection, and the matrices of
the bay are the sums of those of the panels and of the stiffeners.

The stiffeners are added after the panels, at a coordinate `y_s`, with
:meth:`.StiffPanelBay.add_bladestiff1d` or
:meth:`.StiffPanelBay.add_bladestiff2d`. Both may have a base, a
:class:`.Shell` bonded below the skin with its offset, using the Ritz
constants of the skin, and a flange:

- :class:`.BladeStiff1D`: the flange is a beam along `x` whose
  displacements are those of the skin along `y = y_s`, which adds no
  degree of freedom, and whose local buckling is not represented;
- :class:`.BladeStiff2D`: the flange is a plate with its own ``mf`` by
  ``nf`` terms, connected to the base, or to the skin, by penalty
  stiffnesses, which represents its local buckling, see
  :meth:`.StiffPanelBay.get_size`. On a curved bay the base is a
  cylindrical shell and the connection follows the rotation of the normal
  of the skin with the kinematics of the skin, Sanders' (the default) or
  Donnell's. The ends of the flange take the boundary conditions of the
  skin through the connection at its root, the displacement of the flange
  normal to the skin following `w` and the displacement normal to the
  flange following `v`, i.e. the rib that supports the skin also holds the
  blade over its height; a stiffener that the rib does not hold, e.g.
  ending at the bay or running through a mouse hole of the rib, gets free
  end conditions of the flange where the rib does not hold it. The edge
  of the flange is connected to the middle surface of the skin, or, with
  ``face='lower'``, to the face of the base or of the skin, see
  :ref:`bladestiff2d_face`.

The matrices :meth:`.StiffPanelBay.calc_kC`,
:meth:`.StiffPanelBay.calc_kG`, :meth:`.StiffPanelBay.calc_kM`,
:meth:`.StiffPanelBay.calc_kA` and :meth:`.StiffPanelBay.calc_cA`, and the
vector :meth:`.StiffPanelBay.calc_fext` are solved with ``structsolve`` as
those of a :class:`.Shell`, e.g. ``lb(bay.calc_kC(), bay.calc_kG())``. The
displacements of the skin and of the stiffeners are calculated with
:meth:`.StiffPanelBay.uvw_skin` and :meth:`.StiffPanelBay.uvw_stiffener`
and plotted with :meth:`.StiffPanelBay.plot_skin` and
:meth:`.StiffPanelBay.plot_stiffener`. The flutter of the bay with the
piston theory is described in :ref:`aeroelasticity`.


.. _bladestiff2d_face:

Flange at the face of the base
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The flange of a :class:`.BladeStiff2D` lies on the side of negative `z` of
the skin, inside a cylinder, below the base when there is one. By default,
``face=None``, its edge is connected to the middle surface of the skin at
`y = y_s`, and its height ``bf`` is measured from that surface: the flange
overlaps the skin over `h/2` and the base over its thickness `h_b`. With
``face='lower'`` (:meth:`.StiffPanelBay.add_bladestiff2d`) the edge is
connected to the face of the base on the side of the flange, `z_f = -(h/2
+ h_b)`, or to the lower face of the skin without base, `z_f = -h/2`, and
``bf`` is the height from that face, as a blade whose height is given from
the surface of the skin or of its base. The option follows the key
``'face'`` of the connection ``'BFycte'`` of :class:`.MultiDomain`, see
:mod:`panels.multidomain.connections.kCBFycte_face`.

The points of the face follow the Kirchhoff-Love kinematics of the skin,
whose Ritz constants the base shares,

.. math::

    u(z_f) = u - z_f w_{,x}, \qquad v(z_f) = \left(1 + \frac{z_f}{r}\right)
    v - z_f w_{,y}, \qquad -\phi_y = w_{,y} - \frac{v}{r}

and the penalty energy of the connection is

.. math::

    U = \frac{1}{2} \int_0^a k_t \left[ (u(z_f) - u_f)^2 + (v(z_f) - w_f)^2
        + (w + v_f)^2 \right] + k_r \left( w_{,y} - \frac{v}{r} - w_{f,y}
        \right)^2 dx

with the penalty constants of :func:`.calc_kt_kr` of type ``'ycte'``. On
a curved bay the terms `z_f v/r` and `v/r` are those of the Sanders-Koiter
kinematics, with both stiffener models by default
(``kinematics='sanders'``): a rigid rotation `\alpha` of the cylinder about
its axis moves the face by `(r + z_f) \alpha`, the root of the flange,
rotating with the cylinder, by the same amount, and the connection stores
no energy. With ``kinematics='model'`` the model
``'bladestiff2d_clt_donnell'`` drops both terms, as its connection at the
middle surface does: the rigid rotation then leaves the residuals `-z_f
\alpha` of `v(z_f) = w_f` and `\alpha` of the rotation, and a
``UserWarning`` is issued. On a flat bay `1/r = 0`. The kernels are those
of :mod:`panels.stiffener.models.bladestiff2d_clt_face`, derived in
``theory/multidomain_panels/bladestiff2d_clt_face``; the block of the
flange does not depend on the face.

On a bay without base the connection at the face equals that of a
:class:`.MultiDomain` model of the same skin and flange with ``'BFycte'``
and ``face='lower'``: with the penalty method the two give the same
stiffness matrix to round-off.
