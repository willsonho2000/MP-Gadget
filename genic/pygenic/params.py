"""Parameter file parsing, following genic/params.c and libgadget/utils/paramset.c."""

import re
from types import SimpleNamespace

from .physconst import CM_PER_MPC, message

REQUIRED = True
OPTIONAL = False

# (name, type, required, default, help). Mirrors create_parameters() in genic/params.c.
SCHEMA = [
    ("FileWithInputSpectrum", str, REQUIRED, "", "File containing input power spectrum, from CLASS or CAMB."),
    ("OutputDir", str, REQUIRED, "", "Output directory in which to store the ICs"),
    ("FileBase", str, REQUIRED, "", "File name of the ICs."),
    ("Omega0", float, REQUIRED, 0.2814, "Total matter density, cdm + baryons at z=0."),
    ("OmegaBaryon", float, REQUIRED, 0.0464, "Omega Baryon."),
    ("OmegaLambda", float, REQUIRED, 0.7186, "Dark energy density at z=0"),
    ("HubbleParam", float, REQUIRED, 0.697, "Hubble parameter"),
    ("ProduceGas", int, REQUIRED, 0, "Should we create baryon particles?"),
    ("BoxSize", float, REQUIRED, 0, "Size of box in internal units."),
    ("Redshift", float, REQUIRED, 99, "Starting redshift"),
    ("Nmesh", int, OPTIONAL, 0, "Size of the FFT grid used to estimate displacements."),
    ("Ngrid", int, REQUIRED, 0, "Size of regular grid on which the undisplaced CDM particles are created."),
    ("NgridGas", int, OPTIONAL, -1, "Size of regular grid on which the undisplaced gas particles are created."),
    ("Seed", int, REQUIRED, 0, "Random number generator seed for the phases of the Gaussian random field."),
    ("MakeGlassGas", int, OPTIONAL, -1, "Generate Glass IC for gas instead of Grid IC."),
    ("MakeGlassCDM", int, OPTIONAL, 0, "Generate Glass IC for CDM instead of Grid IC."),
    ("PerturbMass", int, OPTIONAL, 0, "If 1, put the baryon-CDM density difference in the particle masses, "
                                      "not in separate displacements. Grids only."),
    ("MakePerturbDM", int, OPTIONAL, 1, "With PerturbMass = 1: if 0, the CDM masses stay uniform and the gas masses "
                                          "carry the whole baryon-CDM difference; both species follow the CDM."),
    ("UnitaryAmplitude", int, OPTIONAL, 1, "If 1, Fourier mode amplitudes are not scattered."),
    ("WhichSpectrum", int, OPTIONAL, 2, "Type of spectrum, 2 for file "),
    ("Omega_fld", float, OPTIONAL, 0, "Energy density of dark energy fluid."),
    ("w0_fld", float, OPTIONAL, -1., "Dark energy equation of state"),
    ("wa_fld", float, OPTIONAL, 0, "Dark energy evolution parameter"),
    ("CLASS_Radiation", int, OPTIONAL, 0, "If enabled, we enforce that sum(Omega_i) = 1."),
    ("DifferentTransferFunctions", int, OPTIONAL, 1, "Use species specific transfer functions for baryon and CDM."),
    ("ScaleDepVelocity", int, OPTIONAL, -1, "Use scale dependent velocity transfer functions."),
    ("FileWithTransferFunction", str, OPTIONAL, "", "File containing CLASS formatted transfer functions."),
    ("CMBTemperature", float, OPTIONAL, 2.7255, "CMB temperature in K"),
    ("RadiationOn", float, OPTIONAL, 1, "Include radiation in the background."),
    ("SavePrePos", int, OPTIONAL, 1, "Save the pre-displacement positions in the snapshot."),
    ("PrePosGridCenter", int, OPTIONAL, 0, "Set pre-displacement positions at the center of the grid"),
    ("Sigma8", float, OPTIONAL, -1, "Renormalise Sigma8 to this number if positive"),
    ("InputPowerRedshift", float, OPTIONAL, -1, "Redshift of the input power. Negative means the starting redshift."),
    ("PrimordialIndex", float, OPTIONAL, 0.971, "Tilting power, ignored for tabulated input."),
    ("UnitVelocity_in_cm_per_s", float, OPTIONAL, 1e5, "Velocity unit in cm/sec."),
    ("UnitLength_in_cm", float, OPTIONAL, CM_PER_MPC / 1000, "Length unit in cm."),
    ("UnitMass_in_g", float, OPTIONAL, 1.989e43, "Mass unit in g."),
    ("NumPartPerFile", int, OPTIONAL, 1024 * 1024 * 128, "Number of particles per striped bigfile."),
]

_BLANKS = " \t\r\n="
_COMMENTS = "%#"
# A name, then blanks or '=', then the value up to a comment
_LINE = re.compile(r"([^ \t\r\n=]+)[ \t\r\n=]*([^%#]*)")


def _convert(typ, value):
    if typ is int:
        # atoi-like: accept "1", "1.0" and "1e3"
        try:
            return int(value)
        except ValueError:
            return int(float(value))
    if typ is float:
        return float(value)
    return value


def parse_parameter_text(text):
    """Parse 'Name = value # comment' lines into a dict of strings, like param_emit()."""
    raw = {}
    for lineno, line in enumerate(text.split("\n")):
        stripped = line.lstrip(_BLANKS)
        if not stripped or stripped[0] in _COMMENTS:
            continue
        name, value = _LINE.match(stripped).groups()
        if not value:
            raise ValueError("Line %d : `%s` is malformed." % (lineno, line))
        raw[name] = value.strip()
    return raw


def read_parameters(text):
    """Return a dict of all parameters with defaults filled in and types converted."""
    raw = parse_parameter_text(text)
    schema = {s[0]: s for s in SCHEMA}
    unknown = [name for name in raw if name not in schema]
    if unknown:
        raise ValueError("Parameter(s) %s unknown." % ", ".join("`%s`" % u for u in unknown))
    missing = [s[0] for s in SCHEMA if s[2] is REQUIRED and s[0] not in raw]
    if missing:
        raise ValueError("Parameter(s) %s required, but not set." % ", ".join("`%s`" % m for m in missing))
    ps = {}
    for name, typ, _, default, _ in SCHEMA:
        ps[name] = _convert(typ, raw[name]) if name in raw else default
    return ps


def read_parameterfile(fname, verbose=True):
    """Read a GenIC parameter file. Returns (config, cosmology_params).

    The returned namespaces mirror struct genic_config and the fields of Cosmology
    set in read_parameterfile() of genic/params.c."""
    with open(fname) as fh:
        ps = read_parameters(fh.read())

    if verbose:
        message("----------- Running with Parameters ----------")
        for name, _, _, _, helptext in SCHEMA:
            message("%-31s %-20s # %s" % (name, ps[name], helptext))
        message("----------------------------------------------")

    cp = SimpleNamespace(
        Omega0=ps["Omega0"],
        OmegaLambda=ps["OmegaLambda"],
        OmegaBaryon=ps["OmegaBaryon"],
        HubbleParam=ps["HubbleParam"],
        Omega_fld=ps["Omega_fld"],
        w0_fld=ps["w0_fld"],
        wa_fld=ps["wa_fld"],
        use_class_radiation_convention=ps["CLASS_Radiation"],
        CMBTemperature=ps["CMBTemperature"],
        RadiationOn=ps["RadiationOn"],
    )
    if cp.OmegaLambda > 0 and cp.Omega_fld > 0:
        raise ValueError("Cannot have OmegaLambda and Omega_fld (evolving dark energy) at the same time!")

    redshift = ps["Redshift"]
    c = SimpleNamespace()
    c.ProduceGas = ps["ProduceGas"]
    c.UnitVelocity_in_cm_per_s = ps["UnitVelocity_in_cm_per_s"]
    c.UnitLength_in_cm = ps["UnitLength_in_cm"]
    c.UnitMass_in_g = ps["UnitMass_in_g"]

    # Power spectrum parameters
    powerp = SimpleNamespace()
    powerp.InputPowerRedshift = ps["InputPowerRedshift"]
    if powerp.InputPowerRedshift < 0:
        powerp.InputPowerRedshift = redshift
    powerp.Sigma8 = ps["Sigma8"]
    # Always specify Sigma8 at z=0
    if powerp.Sigma8 > 0:
        powerp.InputPowerRedshift = 0
    powerp.FileWithInputSpectrum = ps["FileWithInputSpectrum"]
    powerp.FileWithTransferFunction = ps["FileWithTransferFunction"]
    powerp.DifferentTransferFunctions = ps["DifferentTransferFunctions"]
    powerp.ScaleDepVelocity = ps["ScaleDepVelocity"]
    # By default ScaleDepVelocity follows DifferentTransferFunctions.
    if powerp.ScaleDepVelocity < 0:
        powerp.ScaleDepVelocity = powerp.DifferentTransferFunctions
    powerp.WhichSpectrum = ps["WhichSpectrum"]
    powerp.PrimordialIndex = ps["PrimordialIndex"]
    c.PowerP = powerp

    # Simulation parameters
    c.SavePrePos = ps["SavePrePos"]
    c.PrePosGridCenter = ps["PrePosGridCenter"]
    c.BoxSize = ps["BoxSize"]
    c.Nmesh = ps["Nmesh"]
    c.Ngrid = ps["Ngrid"]
    c.NgridGas = ps["NgridGas"]
    if c.NgridGas < 0:
        c.NgridGas = c.Ngrid
    if not c.ProduceGas:
        c.NgridGas = 0
    c.Seed = ps["Seed"]
    c.UnitaryAmplitude = ps["UnitaryAmplitude"]
    c.OutputDir = ps["OutputDir"]
    c.InitCondFile = ps["FileBase"]
    c.PerturbMass = ps["PerturbMass"]
    c.MakeGlassGas = ps["MakeGlassGas"]
    # Use a baryon glass by default if the species get different displacements,
    # since that is the way we reproduce the linear growth. Otherwise use a grid by default.
    if c.MakeGlassGas < 0:
        c.MakeGlassGas = 1 if powerp.DifferentTransferFunctions and not c.PerturbMass else 0
    c.MakeGlassCDM = ps["MakeGlassCDM"]
    c.MakePerturbDM = ps["MakePerturbDM"]
    if c.PerturbMass:
        if not (c.ProduceGas and powerp.DifferentTransferFunctions and powerp.WhichSpectrum == 2):
            raise ValueError("PerturbMass needs gas and tabulated transfer functions: set ProduceGas = 1, "
                             "DifferentTransferFunctions = 1 and WhichSpectrum = 2")
        if c.MakeGlassGas or c.MakeGlassCDM:
            raise ValueError("PerturbMass is only available for grids: set MakeGlassGas = 0 and MakeGlassCDM = 0")

    ngrid = max(c.Ngrid, c.NgridGas)
    numpartperfile = ps["NumPartPerFile"]
    c.NumFiles = (ngrid ** 3 + numpartperfile - 1) // numpartperfile

    if powerp.DifferentTransferFunctions and powerp.InputPowerRedshift != redshift and c.ProduceGas:
        message("WARNING: Using different transfer functions but also rescaling power "
                "to account for linear growth. NOT what you want!")
    if powerp.DifferentTransferFunctions or powerp.ScaleDepVelocity:
        if len(powerp.FileWithTransferFunction) == 0:
            raise ValueError("For different transfer functions or scale dependent "
                             "growth functions you must specify a transfer function file")

    if c.Nmesh == 0:
        c.Nmesh = 2 * ngrid
    c.TimeIC = 1 / (1 + redshift)
    return c, cp
