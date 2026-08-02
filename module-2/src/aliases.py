"""Alias tables for names the taxonomy does not carry.

`data/places.csv` holds canonical GeoNames names and nothing else: no ISO codes, no
state abbreviations, no exonyms, no alternate-name column. The only all-caps short
name among its 37,993 rows is "FCT" (a Nigerian admin1). Every code or nickname a
free-text location string might use therefore has to come from here.

Two key conventions, because they are easy to get wrong:

* **Code tables are keyed by UPPERCASE literal** (``ISO3_TO_COUNTRY["DEU"]``). Codes
  must be matched against the raw upper-cased token, never against
  :func:`src.normalize.variants` output — the German ``ue -> u`` contraction turns
  ``UAE`` into ``UA``, which is Ukraine's ISO2 code. ``Dubai, UAE`` is a real row in
  ``data/test.csv``, so this is a live hazard, not a hypothetical one.
* **Name tables are keyed by folded text** (``CITY_ALIASES[fold("the big apple")]``),
  so they tolerate case, diacritics and punctuation.

Every value is an exact name string that exists in ``data/places.csv`` at the stated
level; :func:`validate` proves it and ``tests/test_aliases.py`` runs it, so an
unverifiable alias fails the suite rather than silently resolving to nothing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.normalize import fold

if TYPE_CHECKING:  # pragma: no cover - typing only
    from src.taxonomy import Taxonomy

# --------------------------------------------------------------------------------
# Country codes
# --------------------------------------------------------------------------------

# name -> (alpha-3, alpha-2), written against the taxonomy's own spellings. Note
# "The Netherlands", "Czechia", "Cabo Verde", "Timor Leste", "Curacao", "Ivory Coast"
# and "U.S. Virgin Islands" — none match the spelling you would reach for by default.
_COUNTRY_CODES: dict[str, tuple[str, str]] = {
    "Afghanistan": ("AFG", "AF"), "Aland Islands": ("ALA", "AX"), "Albania": ("ALB", "AL"),
    "Algeria": ("DZA", "DZ"), "American Samoa": ("ASM", "AS"), "Andorra": ("AND", "AD"),
    "Angola": ("AGO", "AO"), "Anguilla": ("AIA", "AI"), "Antarctica": ("ATA", "AQ"),
    "Antigua and Barbuda": ("ATG", "AG"), "Argentina": ("ARG", "AR"), "Armenia": ("ARM", "AM"),
    "Aruba": ("ABW", "AW"), "Australia": ("AUS", "AU"), "Austria": ("AUT", "AT"),
    "Azerbaijan": ("AZE", "AZ"), "Bahamas": ("BHS", "BS"), "Bahrain": ("BHR", "BH"),
    "Bangladesh": ("BGD", "BD"), "Barbados": ("BRB", "BB"), "Belarus": ("BLR", "BY"),
    "Belgium": ("BEL", "BE"), "Belize": ("BLZ", "BZ"), "Benin": ("BEN", "BJ"),
    "Bermuda": ("BMU", "BM"), "Bhutan": ("BTN", "BT"), "Bolivia": ("BOL", "BO"),
    "Bonaire, Saint Eustatius and Saba ": ("BES", "BQ"),  # trailing space is part of the name
    "Bosnia and Herzegovina": ("BIH", "BA"), "Botswana": ("BWA", "BW"),
    "Bouvet Island": ("BVT", "BV"), "Brazil": ("BRA", "BR"),
    "British Indian Ocean Territory": ("IOT", "IO"), "British Virgin Islands": ("VGB", "VG"),
    "Brunei": ("BRN", "BN"), "Bulgaria": ("BGR", "BG"), "Burkina Faso": ("BFA", "BF"),
    "Burundi": ("BDI", "BI"), "Cabo Verde": ("CPV", "CV"), "Cambodia": ("KHM", "KH"),
    "Cameroon": ("CMR", "CM"), "Canada": ("CAN", "CA"), "Cayman Islands": ("CYM", "KY"),
    "Central African Republic": ("CAF", "CF"), "Chad": ("TCD", "TD"), "Chile": ("CHL", "CL"),
    "China": ("CHN", "CN"), "Christmas Island": ("CXR", "CX"), "Cocos Islands": ("CCK", "CC"),
    "Colombia": ("COL", "CO"), "Comoros": ("COM", "KM"), "Cook Islands": ("COK", "CK"),
    "Costa Rica": ("CRI", "CR"), "Croatia": ("HRV", "HR"), "Cuba": ("CUB", "CU"),
    "Curacao": ("CUW", "CW"), "Cyprus": ("CYP", "CY"), "Czechia": ("CZE", "CZ"),
    "Democratic Republic of the Congo": ("COD", "CD"), "Denmark": ("DNK", "DK"),
    "Djibouti": ("DJI", "DJ"), "Dominica": ("DMA", "DM"), "Dominican Republic": ("DOM", "DO"),
    "Ecuador": ("ECU", "EC"), "Egypt": ("EGY", "EG"), "El Salvador": ("SLV", "SV"),
    "Equatorial Guinea": ("GNQ", "GQ"), "Eritrea": ("ERI", "ER"), "Estonia": ("EST", "EE"),
    "Eswatini": ("SWZ", "SZ"), "Ethiopia": ("ETH", "ET"), "Falkland Islands": ("FLK", "FK"),
    "Faroe Islands": ("FRO", "FO"), "Fiji": ("FJI", "FJ"), "Finland": ("FIN", "FI"),
    "France": ("FRA", "FR"), "French Guiana": ("GUF", "GF"), "French Polynesia": ("PYF", "PF"),
    "French Southern Territories": ("ATF", "TF"), "Gabon": ("GAB", "GA"), "Gambia": ("GMB", "GM"),
    "Georgia": ("GEO", "GE"), "Germany": ("DEU", "DE"), "Ghana": ("GHA", "GH"),
    "Gibraltar": ("GIB", "GI"), "Greece": ("GRC", "GR"), "Greenland": ("GRL", "GL"),
    "Grenada": ("GRD", "GD"), "Guadeloupe": ("GLP", "GP"), "Guam": ("GUM", "GU"),
    "Guatemala": ("GTM", "GT"), "Guernsey": ("GGY", "GG"), "Guinea": ("GIN", "GN"),
    "Guinea-Bissau": ("GNB", "GW"), "Guyana": ("GUY", "GY"), "Haiti": ("HTI", "HT"),
    "Heard Island and McDonald Islands": ("HMD", "HM"), "Honduras": ("HND", "HN"),
    "Hong Kong": ("HKG", "HK"), "Hungary": ("HUN", "HU"), "Iceland": ("ISL", "IS"),
    "India": ("IND", "IN"), "Indonesia": ("IDN", "ID"), "Iran": ("IRN", "IR"),
    "Iraq": ("IRQ", "IQ"), "Ireland": ("IRL", "IE"), "Isle of Man": ("IMN", "IM"),
    "Israel": ("ISR", "IL"), "Italy": ("ITA", "IT"), "Ivory Coast": ("CIV", "CI"),
    "Jamaica": ("JAM", "JM"), "Japan": ("JPN", "JP"), "Jersey": ("JEY", "JE"),
    "Jordan": ("JOR", "JO"), "Kazakhstan": ("KAZ", "KZ"), "Kenya": ("KEN", "KE"),
    "Kiribati": ("KIR", "KI"), "Kosovo": ("XKX", "XK"), "Kuwait": ("KWT", "KW"),
    "Kyrgyzstan": ("KGZ", "KG"), "Laos": ("LAO", "LA"), "Latvia": ("LVA", "LV"),
    "Lebanon": ("LBN", "LB"), "Lesotho": ("LSO", "LS"), "Liberia": ("LBR", "LR"),
    "Libya": ("LBY", "LY"), "Liechtenstein": ("LIE", "LI"), "Lithuania": ("LTU", "LT"),
    "Luxembourg": ("LUX", "LU"), "Macao": ("MAC", "MO"), "Madagascar": ("MDG", "MG"),
    "Malawi": ("MWI", "MW"), "Malaysia": ("MYS", "MY"), "Maldives": ("MDV", "MV"),
    "Mali": ("MLI", "ML"), "Malta": ("MLT", "MT"), "Marshall Islands": ("MHL", "MH"),
    "Martinique": ("MTQ", "MQ"), "Mauritania": ("MRT", "MR"), "Mauritius": ("MUS", "MU"),
    "Mayotte": ("MYT", "YT"), "Mexico": ("MEX", "MX"), "Micronesia": ("FSM", "FM"),
    "Moldova": ("MDA", "MD"), "Monaco": ("MCO", "MC"), "Mongolia": ("MNG", "MN"),
    "Montenegro": ("MNE", "ME"), "Montserrat": ("MSR", "MS"), "Morocco": ("MAR", "MA"),
    "Mozambique": ("MOZ", "MZ"), "Myanmar": ("MMR", "MM"), "Namibia": ("NAM", "NA"),
    "Nauru": ("NRU", "NR"), "Nepal": ("NPL", "NP"),
    "Netherlands Antilles": ("ANT", "AN"),  # dissolved 2010; node still present
    "New Caledonia": ("NCL", "NC"), "New Zealand": ("NZL", "NZ"), "Nicaragua": ("NIC", "NI"),
    "Niger": ("NER", "NE"), "Nigeria": ("NGA", "NG"), "Niue": ("NIU", "NU"),
    "Norfolk Island": ("NFK", "NF"), "North Korea": ("PRK", "KP"),
    "North Macedonia": ("MKD", "MK"), "Northern Mariana Islands": ("MNP", "MP"),
    "Norway": ("NOR", "NO"), "Oman": ("OMN", "OM"), "Pakistan": ("PAK", "PK"),
    "Palau": ("PLW", "PW"), "Palestinian Territory": ("PSE", "PS"), "Panama": ("PAN", "PA"),
    "Papua New Guinea": ("PNG", "PG"), "Paraguay": ("PRY", "PY"), "Peru": ("PER", "PE"),
    "Philippines": ("PHL", "PH"), "Pitcairn": ("PCN", "PN"), "Poland": ("POL", "PL"),
    "Portugal": ("PRT", "PT"), "Puerto Rico": ("PRI", "PR"), "Qatar": ("QAT", "QA"),
    "Republic of the Congo": ("COG", "CG"), "Reunion": ("REU", "RE"), "Romania": ("ROU", "RO"),
    "Russia": ("RUS", "RU"), "Rwanda": ("RWA", "RW"), "Saint Barthelemy": ("BLM", "BL"),
    "Saint Helena": ("SHN", "SH"), "Saint Kitts and Nevis": ("KNA", "KN"),
    "Saint Lucia": ("LCA", "LC"), "Saint Martin": ("MAF", "MF"),
    "Saint Pierre and Miquelon": ("SPM", "PM"),
    "Saint Vincent and the Grenadines": ("VCT", "VC"), "Samoa": ("WSM", "WS"),
    "San Marino": ("SMR", "SM"), "Sao Tome and Principe": ("STP", "ST"),
    "Saudi Arabia": ("SAU", "SA"), "Senegal": ("SEN", "SN"), "Serbia": ("SRB", "RS"),
    "Serbia and Montenegro": ("SCG", "CS"),  # dissolved 2006; node still present
    "Seychelles": ("SYC", "SC"), "Sierra Leone": ("SLE", "SL"), "Singapore": ("SGP", "SG"),
    "Sint Maarten": ("SXM", "SX"), "Slovakia": ("SVK", "SK"), "Slovenia": ("SVN", "SI"),
    "Solomon Islands": ("SLB", "SB"), "Somalia": ("SOM", "SO"), "South Africa": ("ZAF", "ZA"),
    "South Georgia and the South Sandwich Islands": ("SGS", "GS"), "South Korea": ("KOR", "KR"),
    "South Sudan": ("SSD", "SS"), "Spain": ("ESP", "ES"), "Sri Lanka": ("LKA", "LK"),
    "Sudan": ("SDN", "SD"), "Suriname": ("SUR", "SR"), "Svalbard and Jan Mayen": ("SJM", "SJ"),
    "Sweden": ("SWE", "SE"), "Switzerland": ("CHE", "CH"), "Syria": ("SYR", "SY"),
    "Taiwan": ("TWN", "TW"), "Tajikistan": ("TJK", "TJ"), "Tanzania": ("TZA", "TZ"),
    "Thailand": ("THA", "TH"), "The Netherlands": ("NLD", "NL"), "Timor Leste": ("TLS", "TL"),
    "Togo": ("TGO", "TG"), "Tokelau": ("TKL", "TK"), "Tonga": ("TON", "TO"),
    "Trinidad and Tobago": ("TTO", "TT"), "Tunisia": ("TUN", "TN"), "Turkey": ("TUR", "TR"),
    "Turkmenistan": ("TKM", "TM"), "Turks and Caicos Islands": ("TCA", "TC"),
    "Tuvalu": ("TUV", "TV"), "U.S. Virgin Islands": ("VIR", "VI"), "Uganda": ("UGA", "UG"),
    "Ukraine": ("UKR", "UA"), "United Arab Emirates": ("ARE", "AE"),
    "United Kingdom": ("GBR", "GB"), "United States": ("USA", "US"),
    "United States Minor Outlying Islands": ("UMI", "UM"), "Uruguay": ("URY", "UY"),
    "Uzbekistan": ("UZB", "UZ"), "Vanuatu": ("VUT", "VU"), "Vatican": ("VAT", "VA"),
    "Venezuela": ("VEN", "VE"), "Vietnam": ("VNM", "VN"), "Wallis and Futuna": ("WLF", "WF"),
    "Western Sahara": ("ESH", "EH"), "Yemen": ("YEM", "YE"), "Zambia": ("ZMB", "ZM"),
    "Zimbabwe": ("ZWE", "ZW"),
}

ISO3_TO_COUNTRY: dict[str, str] = {a3: name for name, (a3, _) in _COUNTRY_CODES.items()}
ISO2_TO_COUNTRY: dict[str, str] = {a2: name for name, (_, a2) in _COUNTRY_CODES.items()}

#: Codes that appear in the wild but are not ISO 3166. ``ROM`` and ``UAE`` both occur
#: in ``data/test.csv``; ``UK`` is the near-universal informal code for ``GBR``.
NONSTANDARD_COUNTRY_CODES: dict[str, str] = {
    "ROM": "Romania",
    "UAE": "United Arab Emirates",
    "UK": "United Kingdom",
    "ROK": "South Korea",
    "PRC": "China",
}

# --------------------------------------------------------------------------------
# Sub-national abbreviations
# --------------------------------------------------------------------------------

US_STATE_ABBR: dict[str, str] = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California",
    "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware", "DC": "District of Columbia",
    "FL": "Florida", "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois",
    "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana",
    "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts", "MI": "Michigan",
    "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri", "MT": "Montana",
    "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey",
    "NM": "New Mexico", "NY": "New York", "NC": "North Carolina", "ND": "North Dakota",
    "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania",
    "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota", "TN": "Tennessee",
    "TX": "Texas", "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington",
    "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming",
}

CA_PROVINCE_ABBR: dict[str, str] = {
    "AB": "Alberta", "BC": "British Columbia", "MB": "Manitoba", "NB": "New Brunswick",
    "NL": "Newfoundland and Labrador", "NS": "Nova Scotia", "NT": "Northwest Territories",
    "NU": "Nunavut", "ON": "Ontario", "PE": "Prince Edward Island", "QC": "Quebec",
    "SK": "Saskatchewan", "YT": "Yukon",
}

AU_STATE_ABBR: dict[str, str] = {
    "ACT": "Australian Capital Territory", "NSW": "New South Wales",
    "NT": "Northern Territory", "QLD": "Queensland", "SA": "South Australia",
    "TAS": "Tasmania", "VIC": "Victoria", "WA": "Western Australia",
}

#: Two-letter strings that are simultaneously a country ISO2 and a US state abbreviation.
#: ``Berlin, DE`` means Germany; ``Delaware City, DE - Other, USA`` means Delaware — both
#: appear in ``data/test.csv``. The matcher must disambiguate from surrounding context
#: rather than picking a table; this set exists so it can tell when it must.
AMBIGUOUS_TWO_LETTER: frozenset[str] = frozenset(ISO2_TO_COUNTRY) & frozenset(US_STATE_ABBR)

#: ``NA`` is Namibia's ISO2 code, but in this dataset it is overwhelmingly the Workday
#: "not applicable" filler — ``Gauteng, NA - South Africa, South Africa, Africa`` is a
#: real ``data/test.csv`` row. Treat a bare ``NA`` segment as noise, not as a country.
NOISE_CODES: frozenset[str] = frozenset({"NA", "N/A", "OTHER", "REGIONAL"})

# --------------------------------------------------------------------------------
# Name aliases (folded keys)
# --------------------------------------------------------------------------------

def _folded(pairs: dict[str, str]) -> dict[str, str]:
    """Fold the keys so lookups tolerate case, diacritics and punctuation."""
    return {fold(k): v for k, v in pairs.items()}


#: Exonyms, historic names, nicknames, and sub-city units that roll up to their
#: containing city. Sub-city rollup is the observed convention:
#: ``Independencia, Lima -> Lima`` and ``Long Island City -> New York City``.
CITY_ALIASES: dict[str, str] = _folded({
    # New York and its boroughs / neighbourhoods (no sub-city tier exists)
    "NYC": "New York City", "New York": "New York City", "the Big Apple": "New York City",
    "Brooklyn": "New York City", "Queens": "New York City", "Bronx": "New York City",
    "The Bronx": "New York City", "Staten Island": "New York City",
    "Manhattan, NY": "New York City", "Flushing": "New York City",
    "Long Island City": "New York City", "Harlem": "New York City",
    # US city shorthands
    "SF": "San Francisco", "LA": "Los Angeles", "PDX": "Portland", "NOLA": "New Orleans",
    "Philly": "Philadelphia", "ATL": "Atlanta", "Vegas": "Las Vegas",
    "Washington DC": "Washington", "Washington, D.C.": "Washington", "D.C.": "Washington",
    # UK / Europe
    "LDN": "London", "Londres": "London", "Greater London": "London",
    "Wien": "Vienna", "Vienne": "Vienna",
    "Munchen": "Munich", "Muenchen": "Munich", "Monaco di Baviera": "Munich",
    "Cologne": "Köln", "Praha": "Prague", "Prag": "Prague",
    "Kobenhavn": "Copenhagen", "Kobnhavn": "Copenhagen", "Copenhague": "Copenhagen",
    "Moskva": "Moscow", "Moskau": "Moscow",
    # Direction matters: the taxonomy stores "Sevilla" natively, so the ENGLISH name
    # is the alias here — the reverse of Florence/Naples/Rome just below.
    "Lisboa": "Lisbon", "Seville": "Sevilla", "Firenze": "Florence", "Napoli": "Naples",
    "Roma": "Rome", "Milano": "Milan", "Torino": "Turin", "Venezia": "Venice",
    "Genève": "Geneva", "Genf": "Geneva", "Zurich": "Zürich", "Basle": "Basel",
    "Den Haag": "The Hague", "s-Gravenhage": "The Hague",
    "Bruxelles": "Brussels", "Brussel": "Brussels",
    "Warszawa": "Warsaw", "Krakow": "Kraków", "Bucuresti": "Bucharest",
    "Athina": "Athens", "Beograd": "Belgrade", "Kyyiv": "Kyiv", "Kiev": "Kyiv",
    "Goteborg": "Gothenburg", "Helsingfors": "Helsinki",
    # Asia
    "Peking": "Beijing", "北京": "Beijing", "Shanghai City": "Shanghai",
    "Bombay": "Mumbai", "Bangalore": "Bengaluru", "Calcutta": "Kolkata",
    "Madras": "Chennai", "Poona": "Pune",
    "Saigon": "Ho Chi Minh City", "HCMC": "Ho Chi Minh City",
    "Constantinople": "Istanbul", "Stamboul": "Istanbul",
    "Tokyo City": "Tokyo", "Seoul City": "Seoul",
    # Americas
    "CDMX": "Mexico City", "Ciudad de Mexico": "Mexico City", "Distrito Federal": "Mexico City",
    # "Bogota D.C." is the admin1; the city below it is "Bogotá". Most-granular wins.
    "Rio": "Rio de Janeiro", "Sao Paolo": "São Paulo", "Bogota D.C": "Bogotá",
    "YYZ": "Toronto", "YVR": "Vancouver", "Montreal QC": "Montreal",
})

#: Colloquial and non-English country names.
COUNTRY_ALIASES: dict[str, str] = _folded({
    "Holland": "The Netherlands", "Netherlands": "The Netherlands",
    "Nederland": "The Netherlands", "Pays-Bas": "The Netherlands",
    "Deutschland": "Germany", "Allemagne": "Germany",
    "Schweiz": "Switzerland", "Suisse": "Switzerland", "Svizzera": "Switzerland",
    "Czech Republic": "Czechia", "Cesko": "Czechia",
    "Korea": "South Korea", "Republic of Korea": "South Korea",
    "Cote d'Ivoire": "Ivory Coast", "Côte d’Ivoire": "Ivory Coast",
    "Cape Verde": "Cabo Verde", "Swaziland": "Eswatini", "Burma": "Myanmar",
    "Macedonia": "North Macedonia", "East Timor": "Timor Leste",
    "Russian Federation": "Russia", "Great Britain": "United Kingdom",
    "England": "United Kingdom", "Britain": "United Kingdom",
    "USA": "United States", "U.S.": "United States", "U.S.A.": "United States",
    "United States of America": "United States", "America": "United States",
    "Espana": "Spain", "Brasil": "Brazil", "Italia": "Italy",
    "Osterreich": "Austria", "Sverige": "Sweden", "Norge": "Norway",
    "Danmark": "Denmark", "Suomi": "Finland", "Nippon": "Japan",
    "Vatican City": "Vatican", "Holy See": "Vatican",
    "UAE": "United Arab Emirates", "Emirates": "United Arab Emirates",
})

#: Non-English or historic names for states / provinces / regions.
ADMIN1_ALIASES: dict[str, str] = _folded({
    # German admin1 naming is inconsistent in the source data: Bavaria/Hesse/Saxony are
    # anglicised, but Rheinland-Pfalz and Mecklenburg-Vorpommern are not, and
    # Baden-Wurttemberg carries no umlaut. So the alias direction flips per row.
    "Bayern": "Bavaria", "Niedersachsen": "Lower Saxony",
    "Nordrhein-Westfalen": "North Rhine-Westphalia", "Sachsen": "Saxony",
    "Rhineland-Palatinate": "Rheinland-Pfalz", "Hessen": "Hesse",
    "Mecklenburg-West Pomerania": "Mecklenburg-Vorpommern",
    "Thuringen": "Thuringia", "Baden-Württemberg": "Baden-Wurttemberg",
    "Zuid-Holland": "South Holland", "Noord-Holland": "North Holland",
    "Noord-Brabant": "North Brabant",
    "Kyonggi-do": "Gyeonggi-do", "Kyongsangnam-do": "Gyeongsangnam-do",
    "Andalucia": "Andalusia", "Cataluna": "Catalonia", "Catalunya": "Catalonia",
    "Pais Vasco": "Basque Country", "Islas Baleares": "Balearic Islands",
    "Lombardia": "Lombardy", "Toscana": "Tuscany", "Piemonte": "Piedmont",
    "Sicilia": "Sicily", "Sardegna": "Sardinia",
    "Ile-de-France": "Île-de-France", "Provence": "Provence-Alpes-Côte d'Azur",
    "Vest-Agder": "Agder", "Aust-Agder": "Agder",  # merged into Agder in 2020
})

#: Vague or supra-national regions, mapped to the smallest node that contains them.
#: These are never left blank — ``Remote - EU -> Europe``, ``Remote (US) ->
#: United States`` — so "roll up, do not abstain" is the validated behaviour.
REGION_TERMS: dict[str, tuple[str, str]] = {
    fold(k): v for k, v in {
        "NoVa": ("admin1", "Virginia"),
        "Northern Virginia": ("admin1", "Virginia"),
        "Bay Area": ("admin1", "California"),
        "SF Bay Area": ("admin1", "California"),
        "San Francisco Bay Area": ("admin1", "California"),
        "Silicon Valley": ("admin1", "California"),
        "SoCal": ("admin1", "California"),
        "Socal": ("admin1", "California"),
        "New England": ("country", "United States"),
        "Nordics": ("continent", "Europe"),
        "Scandinavia": ("continent", "Europe"),
        "Benelux": ("continent", "Europe"),
        "EU": ("continent", "Europe"),
        "EMEA": ("continent", "Europe"),
        "DACH": ("continent", "Europe"),
        "Europa": ("continent", "Europe"),
        "APAC": ("continent", "Asia"),
        "LATAM": ("continent", "South America"),
        "Centroamérica y Caribe": ("continent", "North America"),
        "Central America": ("continent", "North America"),
    }.items()
}


def validate(taxonomy: "Taxonomy") -> list[str]:
    """Return a problem string for every alias whose target is not a real node.

    Empty list means every table entry resolves. ``tests/test_aliases.py`` asserts
    exactly that, so an alias invented from memory fails the suite instead of
    silently resolving to nothing at run time.
    """
    problems: list[str] = []

    def check(table: dict[str, str], level: str, label: str) -> None:
        for key, target in table.items():
            if not taxonomy.by_name(fold(target), level):
                problems.append(f"{label}[{key!r}] -> {target!r} is not a {level} node")

    check(ISO3_TO_COUNTRY, "country", "ISO3_TO_COUNTRY")
    check(ISO2_TO_COUNTRY, "country", "ISO2_TO_COUNTRY")
    check(NONSTANDARD_COUNTRY_CODES, "country", "NONSTANDARD_COUNTRY_CODES")
    check(US_STATE_ABBR, "admin1", "US_STATE_ABBR")
    check(CA_PROVINCE_ABBR, "admin1", "CA_PROVINCE_ABBR")
    check(AU_STATE_ABBR, "admin1", "AU_STATE_ABBR")
    check(CITY_ALIASES, "city", "CITY_ALIASES")
    check(COUNTRY_ALIASES, "country", "COUNTRY_ALIASES")
    check(ADMIN1_ALIASES, "admin1", "ADMIN1_ALIASES")

    for key, (level, target) in REGION_TERMS.items():
        if not taxonomy.by_name(fold(target), level):
            problems.append(f"REGION_TERMS[{key!r}] -> {target!r} is not a {level} node")

    return problems
