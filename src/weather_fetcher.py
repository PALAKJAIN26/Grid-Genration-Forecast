import pandas as pd
import numpy as np

try:
    import pvlib
    from pvlib.location import Location
    USE_PVLIB = True
except ImportError:
    USE_PVLIB = False

def get_clearsky_fallback(times, lat):
    """
    Fallback clear sky model using simple trigonometric approximation
    if pvlib is not installed.
    """
    days = times.dayofyear
    hours = times.hour
    
    # Very rough solar elevation approximation
    declination = 23.45 * np.sin(np.radians(360/365 * (days - 81)))
    hour_angle = 15 * (hours - 12)
    
    sin_elevation = (np.sin(np.radians(lat)) * np.sin(np.radians(declination)) + 
                     np.cos(np.radians(lat)) * np.cos(np.radians(declination)) * np.cos(np.radians(hour_angle)))
    
    elevation = np.degrees(np.arcsin(np.clip(sin_elevation, -1, 1)))
    
    ghi = np.maximum(0, 1000 * sin_elevation)
    dni = np.where(ghi > 0, ghi * 0.8, 0)
    dhi = np.where(ghi > 0, ghi * 0.2, 0)
    
    return pd.DataFrame({'ghi': ghi, 'dni': dni, 'dhi': dhi}, index=times), elevation

def generate_synthetic_weather(lat, lon, year=2025, is_wind_site=False):
    tz = 'Asia/Kolkata'
    times = pd.date_range(start=f'{year}-01-01 00:00', 
                          end=f'{year}-12-31 23:00', 
                          freq='H', tz=tz)
    
    if USE_PVLIB:
        location = Location(lat, lon, tz=tz, altitude=900, name="Karnataka_Site")
        cs = location.get_clearsky(times)
        solar_elevation = location.get_solarposition(times)['elevation'].values
    else:
        cs, solar_elevation = get_clearsky_fallback(times, lat)
    
    np.random.seed(int(lat * 1000 + lon * 1000)) 
    days = times.dayofyear
    
    monsoon_factor = np.where((days >= 150) & (days <= 270), 0.5, 0.85)
    
    daily_noise = np.random.normal(0, 0.1, len(times) // 24 + 1)
    hourly_noise = np.random.normal(0, 0.1, len(times))
    
    cloud_transmittance = np.repeat(daily_noise[:365], 24) * 0.5 + hourly_noise * 0.5 + monsoon_factor
    cloud_transmittance = np.clip(cloud_transmittance, 0.1, 1.0)
    
    ghi = cs['ghi'] * cloud_transmittance
    dni = cs['dni'] * cloud_transmittance
    dhi = cs['dhi'] * cloud_transmittance + (cs['ghi'] - ghi) * 0.3 
    
    ghi = np.clip(ghi, 0, None)
    dni = np.clip(dni, 0, None)
    dhi = np.clip(dhi, 0, None)
    
    base_temp = 25.0
    seasonal_temp = -5.0 * np.cos(2 * np.pi * (days - 15) / 365) 
    diurnal_temp = np.clip(solar_elevation / 10, -5, 10)
    
    temp_air = base_temp + seasonal_temp + diurnal_temp + np.random.normal(0, 1.0, len(times))
    
    shape = 2.0
    scale = 7.5 if is_wind_site else 4.0 
    
    seasonal_wind_multiplier = np.where((days >= 150) & (days <= 240), 1.5, 1.0)
    
    wind_speed = np.random.weibull(shape, len(times)) * scale * seasonal_wind_multiplier
    wind_speed = np.clip(wind_speed, 0, 25.0) 
    
    base_wind_dir = np.where((days >= 150) & (days <= 240), 225, 45) 
    wind_direction = (base_wind_dir + np.random.normal(0, 30, len(times))) % 360
    
    df = pd.DataFrame({
        'timestamp': times,
        'latitude': lat,
        'longitude': lon,
        'ghi': ghi.values,
        'dni': dni.values,
        'dhi': dhi.values,
        'temp_air': temp_air.values,
        'wind_speed': wind_speed,
        'wind_direction': wind_direction
    })
    
    return df

if __name__ == "__main__":
    df = generate_synthetic_weather(14.1, 77.2)
    print(df.head())
