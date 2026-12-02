"""
travel_data.py: FAKE travel data (plain Python lists), so the example runs offline
and the tests know exactly what each tool returns.
"""

# (from, to, mode, fare per person in Rs., journey time)
TRAVEL_OPTIONS = [
    ("Delhi", "Jaipur", "Shatabdi Express (train, AC chair car)", 900, "4h 30m"),
    ("Delhi", "Jaipur", "Volvo AC bus", 750, "5h 30m"),
    ("Delhi", "Jaipur", "Flight", 3800, "1h 05m"),
    ("Jaipur", "Delhi", "Shatabdi Express (train, AC chair car)", 900, "4h 30m"),
    ("Jaipur", "Delhi", "Volvo AC bus", 750, "5h 30m"),
    ("Delhi", "Udaipur", "Mewar Express (train, 3A sleeper)", 1300, "12h 00m"),
    ("Delhi", "Udaipur", "Flight", 4500, "1h 15m"),
    ("Udaipur", "Delhi", "Mewar Express (train, 3A sleeper)", 1300, "12h 00m"),
    ("Jaipur", "Udaipur", "Volvo AC bus", 850, "7h 00m"),
]

# (city, hotel name, price per room per night in Rs., guest rating out of 5)
HOTELS = [
    ("Jaipur", "Hotel Pink Pearl", 1400, 3.9),
    ("Jaipur", "Umaid Haveli", 2200, 4.3),
    ("Jaipur", "Amber Courtyard", 3100, 4.5),
    ("Jaipur", "Rambagh Palace", 45000, 4.9),
    ("Udaipur", "Lake View Inn", 1600, 4.0),
    ("Udaipur", "Jagat Niwas Palace", 3500, 4.4),
]

# (city, attraction, entry fee per person in Rs., closed on)
ATTRACTIONS = [
    ("Jaipur", "Amber Fort", 200, None),
    ("Jaipur", "City Palace", 300, None),
    ("Jaipur", "Hawa Mahal", 50, None),
    ("Jaipur", "Jantar Mantar", 50, None),
    ("Jaipur", "Nahargarh Fort", 50, None),
    ("Jaipur", "Albert Hall Museum", 40, "Monday"),
    ("Udaipur", "City Palace Udaipur", 300, None),
    ("Udaipur", "Lake Pichola boat ride", 400, None),
    ("Udaipur", "Saheliyon ki Bari", 10, None),
]
