"""Solution and hydrate balances on an anhydrous solute basis."""


def mass_fraction(molality, molar_mass):
    """mol/kg of water and g/mol → kg of anhydrous salt per kg of solution."""
    if molality < 0 or molar_mass <= 0:
        raise ValueError("Invalid molality or molar mass")
    salt = molality*molar_mass
    return salt/(1000+salt)


def crystal_mass(feed, x_in, x_mother, x_crystal=1, evaporated=0):
    """Crystal mass (including bound water) or rate in feed units."""
    if not 0 <= evaporated < feed or not 0 <= x_mother < x_crystal <= 1:
        raise ValueError("Check evaporation and phase compositions")
    x_slurry = feed*x_in/(feed-evaporated)
    if not x_mother <= x_slurry <= x_crystal:
        raise ValueError("Slurry composition outside two-phase interval")
    return (feed*(x_in-x_mother) + evaporated*x_mother)/(x_crystal-x_mother)


def cooling_duty(feed, cp, drop, crystals, heat, evaporated=0, latent=0):
    """Heat removal in W, including evaporative cooling.

    Mass rates in kg/h. heat is heat released per kg of crystals in J/kg.
    Negative duty means an external supply of heat is required.
    """
    if not 0 <= crystals <= feed-evaporated or min(drop, evaporated, latent) < 0:
        raise ValueError("Check mass rates and temperature drop")
    if cp <= 0 or (evaporated and not latent):
        raise ValueError("Missing or invalid thermal properties")
    return (feed*cp*drop + crystals*heat - evaporated*latent)/3600
