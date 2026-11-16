"""Venue reference data: the single copy of ``location_info`` plus name normalisation.

``location_info`` maps a *normalised* venue name to its coordinates and whether it is an
indoor or outdoor attraction. The raw City Card export uses underscores instead of spaces
(``Van_Gogh_museum``); :func:`normalize_location_name` is the one place that converts them.
"""

from __future__ import annotations

DEFAULT_VENUE_TYPE = "Indoor"  # venues missing from ``location_info`` are treated as indoor

location_info = {
    "Rijksmuseum": {"coords": [52.359997, 4.885219], "type": "Indoor"},
    "Moco Museum": {"coords": [52.358658, 4.883991], "type": "Indoor"},
    "Rembrandt Huis": {"coords": [52.369325, 4.901309], "type": "Indoor"},
    "Lookout": {"coords": [52.384379, 4.901306], "type": "Outdoor"},
    "Amsterdam Circle Line": {"coords": [52.3779, 4.8995], "type": "Outdoor"},
    "Onze lieve heer op solder": {"coords": [52.3752, 4.8988], "type": "Indoor"},
    "Stedelijk Museum": {"coords": [52.358102, 4.879793], "type": "Indoor"},
    "Hortus Botanicus": {"coords": [52.366967, 4.907718], "type": "Outdoor"},
    "Diamant Museum Amsterdam": {"coords": [52.359853, 4.883726], "type": "Indoor"},
    "De Kat Verfmolen": {"coords": [52.474668, 4.817688], "type": "Outdoor"}, 
    "Micropia": {"coords": [52.366579, 4.912643], "type": "Indoor"},
    "Artis Royal zoo": {"coords": [52.366050, 4.916300], "type": "Outdoor"},
    "Museum Van Loon": {"coords": [52.363711, 4.893817], "type": "Indoor"},
    "Huis Willet Holthuysen": {"coords": [52.364858, 4.897819], "type": "Indoor"},
    "De Oude Kerk": {"coords": [52.374351, 4.897972], "type": "Indoor"},
    "Rederij Lovers": {"coords": [52.3784, 4.8989], "type": "Outdoor"},
    "NEMO Science Museum": {"coords": [52.374136, 4.912382], "type": "Indoor"},
    "Amsterdam Tulip Museum": {"coords": [52.376887, 4.882142], "type": "Indoor"},
    "This is Holland": {"coords": [52.383790, 4.903423], "type": "Indoor"},
    "Outsider Art Museum": {"coords": [52.3650, 4.9025], "type": "Indoor"},
    "Amsterdam Museum aan de Amstel": {"coords": [52.3650, 4.9025], "type": "Indoor"},
    "HART": {"coords": [52.3650, 4.9025], "type": "Indoor"},
    "Stromma": {"coords": [52.3777, 4.9000], "type": "Outdoor"},
    "Joods Historisch Museum": {"coords": [52.3671, 4.9063], "type": "Indoor"},
    "Amsterdam Icebar Xtracold": {"coords": [52.3663, 4.8993], "type": "Indoor"},
    "Volendams Museum": {"coords": [52.4975, 5.0633], "type": "Indoor"},
    "Rent  Event Volendam": {"coords": [52.4950, 5.0700], "type": "Outdoor"},
    "Madame Tussauds Amsterdam": {"coords": [52.3727, 4.8926], "type": "Indoor"},
    "Eye Film Institute Netherlands": {"coords": [52.3844, 4.9003], "type": "Indoor"},
    "Amsterdam Museum": {"coords": [52.3705, 4.8904], "type": "Indoor"},
    "Heineken Experience": {"coords": [52.3579, 4.8917], "type": "Indoor"},
    "Yellowbike": {"coords": [52.3766, 4.8943], "type": "Outdoor"},
    "Blue Boat Company": {"coords": [52.3606, 4.8834], "type": "Outdoor"},
    "A Bike": {"coords": [52.3620, 4.8820], "type": "Outdoor"}, 
    "Pijpenkabinet": {"coords": [52.3647, 4.8875], "type": "Indoor"},
    "Amsterdam Boat Cruises": {"coords": [52.3780, 4.8980], "type": "Outdoor"},
    "Museum van het Nederlands Uurwerk": {"coords": [52.4740, 4.8160], "type": "Indoor"},
    "Zaans Museum": {"coords": [52.4735, 4.8190], "type": "Indoor"},
    "Grachtenmuseum": {"coords": [52.3662, 4.8879], "type": "Indoor"},
    "Fabrique des Lumieres": {"coords": [52.3865, 4.8727], "type": "Indoor"},
    "Huis Marseille": {"coords": [52.3663, 4.8845], "type": "Indoor"},
    "Rembrandts Amsterdam Experience": {"coords": [52.3655, 4.8950], "type": "Indoor"},
    "De Nieuwe Kerk": {"coords": [52.3739, 4.8924], "type": "Indoor"},
    "Portugeese Synagoge": {"coords": [52.3675, 4.9064], "type": "Indoor"},
    "Rijksmuseum Muiderslot": {"coords": [52.3338, 5.0709], "type": "Outdoor"},
    "Van Gogh museum": {"coords": [52.3584, 4.8811], "type": "Indoor"},
    "Wereldmuseum Tropenmuseum": {"coords": [52.3629, 4.9216], "type": "Indoor"},
    "MacBike Amsterdam CS": {"coords": [52.3785, 4.9006], "type": "Outdoor"},
    "Het Jonge Schaap Houtmolen": {"coords": [52.4750, 4.8180], "type": "Outdoor"},
    "Wevershuis": {"coords": [52.4755, 4.8190], "type": "Indoor"},
    "MacBike Vondelpark": {"coords": [52.3615, 4.8825], "type": "Outdoor"},
    "Houseboat Museum   Woonbootmuseum": {"coords": [52.3670, 4.8826], "type": "Indoor"},
    "Het Scheepvaart museum": {"coords": [52.3716, 4.9150], "type": "Indoor"},
    "National Holocaust Museum": {"coords": [52.3665, 4.9080], "type": "Indoor"},
    "WIA Walking Tour": {"coords": [52.3730, 4.8930], "type": "Outdoor"},
    "MacBike Waterlooplein": {"coords": [52.3685, 4.9030], "type": "Outdoor"},
    "Body Worlds": {"coords": [52.3734, 4.8940], "type": "Indoor"},
    "NXT Museum": {"coords": [52.3920, 4.9080], "type": "Indoor"},
    "Verzetsmuseum": {"coords": [52.3677, 4.9127], "type": "Indoor"},
    "Oliemolen de Zoeker": {"coords": [52.4745, 4.8170], "type": "Outdoor"},
    "Rondvaart Haarlem Smidtje": {"coords": [52.3810, 4.6390], "type": "Outdoor"},
    "De Zaansche Molen Molenmuseum": {"coords": [52.4738, 4.8185], "type": "Indoor"},
    "Molen van Sloten  Kuiperijmuseum": {"coords": [52.3425, 4.7950], "type": "Outdoor"},
    "DIY Foodie Tour": {"coords": [52.3750, 4.8850], "type": "Outdoor"},
    "Allard Pierson Museum": {"coords": [52.3689, 4.8936], "type": "Indoor"},
    "Foam Fotografiemuseum": {"coords": [52.3636, 4.8916], "type": "Indoor"},
    "Architectuurcentrum Amsterdam": {"coords": [52.3725, 4.9100], "type": "Indoor"},
    "Amsterdam ArenA Stadiontours": {"coords": [52.3144, 4.9419], "type": "Indoor"},
    "De Bonte Hen Oliemolen": {"coords": [52.4755, 4.8175], "type": "Outdoor"},
    "Luther Museum": {"coords": [52.3650, 4.9090], "type": "Indoor"},
    "Mokumboot": {"coords": [52.3550, 4.8900], "type": "Outdoor"},
    "Volendam Marken Express": {"coords": [52.4960, 5.0750], "type": "Outdoor"},
    "Red Light Secrets": {"coords": [52.3740, 4.8985], "type": "Indoor"},
    "Fashion for Good": {"coords": [52.3690, 4.8910], "type": "Indoor"},
    "Kuiperij Tiemstra": {"coords": [52.4730, 4.8180], "type": "Indoor"},
    "Tony Chocolonely Super Store": {"coords": [52.3755, 4.8965], "type": "Indoor"},
    "ARTIS Groote Museum": {"coords": [52.3662, 4.9160], "type": "Indoor"},
    "MacBike Oosterdok": {"coords": [52.3765, 4.9060], "type": "Outdoor"},
    "Multatuli Museum": {"coords": [52.3750, 4.8900], "type": "Indoor"},
    "Teylermuseum": {"coords": [52.3805, 4.6400], "type": "Indoor"},
    "Frans Hals Museum": {"coords": [52.3795, 4.6330], "type": "Indoor"},
    "De Drie Fleschjes": {"coords": [52.3740, 4.8920], "type": "Indoor"},
    "House of Bols": {"coords": [52.3582, 4.8805], "type": "Indoor"},
    "Fun Forest": {"coords": [52.3160, 4.8450], "type": "Outdoor"},
    "Forteiland Pampus": {"coords": [52.3645, 5.0690], "type": "Outdoor"},
    "Embassy of the Free Mind": {"coords": [52.3755, 4.8870], "type": "Indoor"},
    "Naarden Vestingmuseum": {"coords": [52.2960, 5.1630], "type": "Outdoor"},
    "Straat Museum": {"coords": [52.4000, 4.8940], "type": "Indoor"},
    "Geelvinck Pianola Museum": {"coords": [52.3780, 4.8830], "type": "Indoor"},
    "Zaanferry": {"coords": [52.3785, 4.8990], "type": "Outdoor"},
    "Boom Chicago": {"coords": [52.3660, 4.8800], "type": "Indoor"},
    "Tsaar Peterhuis": {"coords": [52.4350, 4.8230], "type": "Indoor"},
    "NEMO \"De Studio\"": {"coords": [52.3710, 4.9180], "type": "Indoor"},
    "Cultuurferry": {"coords": [52.3780, 4.9000], "type": "Outdoor"},
    "Our House": {"coords": [52.3660, 4.8970], "type": "Indoor"},
    "Verwey Museum Haarlem": {"coords": [52.3815, 4.6380], "type": "Indoor"},
    "Het Schip": {"coords": [52.3880, 4.8720], "type": "Indoor"},
    "Zuiderzeemuseum Enkhuizen": {"coords": [52.7050, 5.2950], "type": "Outdoor"},
    "Amsterbike": {"coords": [52.3760, 4.9080], "type": "Outdoor"},
    "Cobra Museum": {"coords": [52.3040, 4.8600], "type": "Indoor"},
    "DIY Foodie Tour Jordaan": {"coords": [52.3760, 4.8800], "type": "Outdoor"},
    "The Amsterdam Dungeon": {"coords": [52.3710, 4.8920], "type": "Indoor"},
    "De Dageraad": {"coords": [52.3480, 4.9030], "type": "Indoor"},
    "Yellowbike Noord Tour": {"coords": [52.3850, 4.9000], "type": "Outdoor"},
    "Museum Tot Zover": {"coords": [52.3510, 4.9350], "type": "Indoor"},
    "Singer Laren": {"coords": [52.2580, 5.2230], "type": "Indoor"},
    "Hollandsche Schouwburg": {"coords": [52.3670, 4.9110], "type": "Indoor"},
    "De Schoolmeester Molen": {"coords": [52.4650, 4.8050], "type": "Outdoor"},
    "Vincent meets Rembrandt": {"coords": [52.3730, 4.8930], "type": "Indoor"},
}


# Amsterdam's seven city districts (stadsdelen). The data's STADSDEEL column also contains
# "Algemeen" and surrounding municipalities, so this is reference data, not a filter.
DISTRICT_NAMES = ["Centrum", "Noord", "West", "Zuid", "Oost", "Nieuw-West", "Zuidoost"]


def normalize_location_name(name: str) -> str:
    """Convert a raw LOCATIE value to the name used throughout the project.

    Underscores become spaces and surrounding whitespace is stripped. Runs of spaces are kept
    on purpose (``Rent__Event_Volendam`` -> ``Rent  Event Volendam``) because the keys of
    ``location_info`` contain them.
    """
    return name.replace("_", " ").strip()


def venue_coords(name: str) -> tuple[float, float] | None:
    """``(lat, lon)`` of a venue, or ``None`` when it is not in ``location_info``."""
    info = location_info.get(name)
    if info is None:
        return None
    lat, lon = info["coords"]
    return float(lat), float(lon)


def venue_type(name: str) -> str:
    """``"Indoor"`` or ``"Outdoor"``; unknown venues default to ``DEFAULT_VENUE_TYPE``."""
    info = location_info.get(name)
    return info["type"] if info is not None else DEFAULT_VENUE_TYPE