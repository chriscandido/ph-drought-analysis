"""Province-name harmonisation shared by Module00 (boundary), the damage report and the analysis.

Rules agreed for this project
* Davao City and Zamboanga City stay separate units (they are large enough to be analysed on their own).
* Compostela Valley is Davao de Oro.
* The new Maguindanao del Norte / del Sur are merged back into one Maguindanao.
"""
import re

PROVINCE_ALIASES = {
    'COMPOSTELA VALLEY': 'DAVAO DE ORO',
    'MAGUINDANAO DEL NORTE': 'MAGUINDANAO',
    'MAGUINDANAO DEL SUR': 'MAGUINDANAO',
    'SAMAR (WESTERN SAMAR)': 'SAMAR',
    'WESTERN SAMAR': 'SAMAR',
    'COTABATO (NORTH COTABATO)': 'COTABATO',
    'NORTH COTABATO': 'COTABATO',
    'TAWI TAWI': 'TAWI-TAWI',
}

#: cities that remain their own analysis unit (everything else that is a city maps to nothing special)
KEEP_AS_UNITS = ('DAVAO CITY', 'ZAMBOANGA CITY')


def normalize_name(name):
    """Upper-case, trim, collapse whitespace; spelling variants such as 'Davao Del Sur' compare equal."""
    return re.sub(r'\s+', ' ', str(name).strip().upper())


def canonical(name):
    """Normalised name with project aliases applied."""
    key = normalize_name(name)
    return PROVINCE_ALIASES.get(key, key)


def harmonise_boundary(gdf, prov_col):
    """Apply :func:`canonical` to a boundary GeoDataFrame and dissolve features that now share a name
    (Maguindanao del Norte + del Sur -> one MAGUINDANAO polygon).  Other columns keep the first value."""
    out = gdf.copy()
    out[prov_col] = out[prov_col].map(canonical)
    if out[prov_col].duplicated().any():
        out = out.dissolve(by=prov_col, aggfunc='first', as_index=False)
    return out
