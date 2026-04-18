import geocoder

def get_location():
    try:
        g = geocoder.ip('me')
        return f"{g.latlng[0]}, {g.latlng[1]}"
    except:
        return "Location unavailable"