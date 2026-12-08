"""The toy reactor of the cottax theory notebook VI (~/cottax/docs/source/theory/theory_6_i.ipynb), copied verbatim:
Freidberg's textbook tokamak design as 13 one-line models. Used by figures/make_part3.py (graph and matrices) and shown
on the code slide of part3.qmd. Re-copy if the notebook changes."""
from math import pi

import jax.numpy as jnp
from cottax.assemblies.jax import flat

MU0      = 4e-7 * pi                    # vacuum permeability          [H/m]
E_FUSION = 17.6e6 * 1.602176634e-19     # energy per DT reaction       [J]
KEV      = 1.602176634e-16              # one keV                      [J]
ION_MASS = 2.5                          # average DT ion mass          [amu]


@flat.function('plasma_volume', 'wall_area', 'inverse_aspect_ratio')
def Geometry(major_radius, minor_radius, elongation):
    """Plasma volume, first-wall area and inverse aspect ratio."""
    return (2*pi**2*major_radius*minor_radius**2*elongation,      # m^3
            4*pi**2*major_radius*minor_radius*elongation,         # m^2
            minor_radius/major_radius)


@flat.function('plasma_current')
def Current(driven_current, bootstrap_fraction):
    """Total plasma current: what is driven externally, topped up by what bootstraps."""
    return driven_current/(1.0 - bootstrap_fraction)               # MA


@flat.function('beta_poloidal', 'beta_normalised', 'safety_factor')
def MHD(density, temperature, field_on_axis, plasma_current,
        minor_radius, major_radius, elongation):
    """Poloidal and normalised beta, and the kink safety factor."""
    pressure  = 2.0*density*temperature*KEV                        # Pa
    shaping   = 0.5*(1 + elongation**2)
    field_pol = (MU0*plasma_current*1e6
                 / (2*pi*minor_radius*jnp.sqrt(shaping)))          # T
    beta_tor  = 2*MU0*pressure/field_on_axis**2

    return (2*MU0*pressure/field_pol**2,
            100*beta_tor*minor_radius*field_on_axis/plasma_current,
            2*pi*minor_radius**2*field_on_axis*shaping
            / (MU0*major_radius*plasma_current*1e6))


@flat.function('bootstrap_fraction')
def Bootstrap(inverse_aspect_ratio, beta_poloidal, bootstrap_coeff):
    """The fraction of the plasma current the plasma drives itself."""
    return bootstrap_coeff*jnp.sqrt(inverse_aspect_ratio)*beta_poloidal


@flat.function('fusion_power', 'alpha_power', 'neutron_power')
def Fusion(density, temperature, plasma_volume):
    """DT fusion power, split into its alpha and neutron halves.

    `<sigma v> = 1.1e-24 T^2` is the usual fit over 10 - 20 keV.
    """
    reactivity   = 1.1e-24*temperature**2                          # m^3/s
    fusion_power = (0.25*density**2*reactivity
                    * E_FUSION*plasma_volume/1e6)                  # MW
    return fusion_power, fusion_power/5.0, 4.0*fusion_power/5.0


@flat.function('radiated_power')
def Radiation(density, temperature, plasma_volume, Z_eff):
    """Bremsstrahlung loss out of the plasma."""
    return (5.35e-37*Z_eff*density**2
            * jnp.sqrt(temperature)*plasma_volume/1e6)             # MW


@flat.function('heating_power')
def Heating(alpha_power, radiated_power, auxiliary_power):
    """What is left over to heat the plasma."""
    return alpha_power + auxiliary_power - radiated_power          # MW


@flat.function('confinement_time')
def Confinement(plasma_current, field_on_axis, density, major_radius,
                inverse_aspect_ratio, heating_power, elongation, h_factor):
    """Energy confinement time, ITER98(y,2) ELMy H-mode scaling."""
    return (0.0562*h_factor
            * plasma_current**0.93 * field_on_axis**0.15
            * heating_power**-0.69 * (density/1e19)**0.41
            * ION_MASS**0.19 * major_radius**1.97
            * inverse_aspect_ratio**0.58 * elongation**0.78)       # s


@flat.function('temperature')
def Transport(density, plasma_volume, confinement_time, heating_power):
    """The temperature the plasma settles at.

    In steady state the stored energy `3 n T V` is what the confinement time holds
    against the heating power, so the temperature follows from the other two.
    """
    stored_energy = heating_power*1e6*confinement_time             # J
    return stored_energy/(3.0*density*plasma_volume)/KEV           # keV


@flat.function('wall_load')
def WallLoad(neutron_power, wall_area):
    """Neutron power per unit area of first wall."""
    return neutron_power/wall_area                                 # MW/m^2


@flat.residual('blanket_thickness')
def Shield(blanket_thickness, wall_load,
           attenuation_length, allowable_coil_heating):
    """How thick the blanket and shield have to be.

    Neutron flux attenuates as `exp(-thickness/attenuation_length)`, and the shield
    is sized so that what reaches the TF coil is exactly what the coil tolerates.
    """
    reaching_coil = wall_load*jnp.exp(-blanket_thickness/attenuation_length)
    return reaching_coil/allowable_coil_heating - 1.0

@flat.function('peak_field', 'magnet_energy')
def Magnet(major_radius, minor_radius, blanket_thickness, field_on_axis):
    """Peak field at the TF coil, and the field energy it has to store.    
    """
    bore        = minor_radius + blanket_thickness                 # m
    peak_field  = field_on_axis*major_radius/(major_radius - bore) # T
    bore_volume = 2*pi**2*major_radius*bore**2                     # m^3
    return peak_field, peak_field**2*bore_volume/(2*MU0)           # J


@flat.function('electric_power')
def Plant(fusion_power, auxiliary_power,
          eta_thermal, eta_current_drive):
    """Net electric power out of the plant: what the turbines make, less what the
    current drive draws back in."""
    return (eta_thermal*(fusion_power + auxiliary_power)
            - auxiliary_power/eta_current_drive)                   # MW


MODELS = (Geometry, Current, MHD, Bootstrap, Fusion, Radiation, Heating, Confinement, Transport, WallLoad, Shield,
          Magnet, Plant)


# ---- not in the notebook: the model added on the "wired by hand" / "declared" slides of part3.qmd ----
@flat.function('Z_eff')
def Impurity(wall_load, Z_eff_core, sputter_coeff):
    """Wall erosion raises the plasma's effective charge (erosion taken as proportional to the first-wall load)."""
    return Z_eff_core + sputter_coeff*wall_load
