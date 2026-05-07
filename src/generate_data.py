import pandas as pd
import numpy as np
import hashlib
import os
import logging
from weather_fetcher import generate_synthetic_weather

try:
    import duckdb
    USE_DUCKDB = True
except ImportError:
    import sqlite3
    USE_DUCKDB = False

try:
    import pvlib
    from pvlib.location import Location
    USE_PVLIB = True
except ImportError:
    USE_PVLIB = False

try:
    from windpowerlib import ModelChain, WindTurbine
    USE_WINDLIB = True
except ImportError:
    USE_WINDLIB = False

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

DB_PATH = 'energy_data.db' if not USE_DUCKDB else 'energy_data.duckdb'

def hash_plant_id(raw_name):
    return hashlib.sha256(raw_name.encode()).hexdigest()

def simulate_solar_fallback(weather_df, capacity_mw, is_rooftop=False):
    logging.info("Using PV fallback model (pvlib not installed)...")
    # Simple efficiency model
    # Power = Area * Efficiency * Irradiance * PerformanceRatio
    # Assume PR = 0.75, Eff = 0.18
    # Capacity = Area * Efficiency * 1000 W/m2 => Area = Capacity / (Eff * 1000)
    # Area = capacity_mw * 1e6 / (0.18 * 1000)
    # Generation = Area * Eff * GHI * PR / 1e6 = capacity_mw * 1000 / 1000 * GHI/1000 * PR
    # Generation_mw = capacity_mw * (GHI / 1000) * 0.75
    pr = 0.75
    temperature_penalty = np.maximum(0, weather_df['temp_air'] - 25) * 0.004
    pr_actual = pr * (1 - temperature_penalty)
    
    generation_mw = capacity_mw * (weather_df['ghi'] / 1000) * pr_actual
    generation_mw.index = weather_df['timestamp']
    return generation_mw.clip(lower=0, upper=capacity_mw)

def simulate_solar_pvwatts(weather_df, lat, lon, capacity_mw, is_rooftop=False):
    if not USE_PVLIB:
        return simulate_solar_fallback(weather_df, capacity_mw, is_rooftop)
        
    logging.info("Simulating solar generation with pvlib...")
    location = Location(lat, lon, tz='Asia/Kolkata')
    solar_position = location.get_solarposition(weather_df.index)
    
    tilt = 15 if is_rooftop else 20
    azimuth = 180
    
    irradiance = pvlib.irradiance.get_total_irradiance(
        surface_tilt=tilt,
        surface_azimuth=azimuth,
        solar_zenith=solar_position['apparent_zenith'],
        solar_azimuth=solar_position['azimuth'],
        dni=weather_df['dni'],
        ghi=weather_df['ghi'],
        dhi=weather_df['dhi']
    )
    
    cell_temp = pvlib.temperature.pvwatts_celltemp(
        poa_global=irradiance['poa_global'],
        temp_air=weather_df['temp_air'],
        wind_speed=weather_df['wind_speed']
    )
    
    pdc = pvlib.pvsystem.pvwatts_dc(
        g_poa_effective=irradiance['poa_global'],
        temp_cell=cell_temp,
        pdc0=capacity_mw * 1e6, 
        gamma_pdc=-0.004,
        temp_ref=25.0
    )
    
    pdc = pdc.fillna(0)
    pac = pvlib.inverter.pvwatts(pdc, pdc0=capacity_mw * 1e6 / 1.1)
    
    generation_mw = pac / 1e6
    return generation_mw

def simulate_wind_fallback(weather_df, capacity_mw):
    logging.info("Using wind fallback model (windpowerlib not installed)...")
    # Simplified generic power curve
    cut_in = 3.0
    rated = 12.0
    cut_out = 25.0
    
    ws = weather_df['wind_speed']
    # Power is proportional to v^3 between cut-in and rated
    factor = np.clip((ws - cut_in) / (rated - cut_in), 0, 1) ** 3
    
    generation_mw = capacity_mw * factor
    # Zero out outside cut-in/cut-out
    generation_mw = np.where((ws < cut_in) | (ws > cut_out), 0, generation_mw)
    return pd.Series(generation_mw, index=weather_df['timestamp']).clip(lower=0, upper=capacity_mw)

def simulate_wind(weather_df, capacity_mw):
    if not USE_WINDLIB:
        return simulate_wind_fallback(weather_df, capacity_mw)
        
    logging.info("Simulating wind generation with windpowerlib...")
    w_df = pd.DataFrame(index=weather_df.index)
    w_df[('wind_speed', 10)] = weather_df['wind_speed']
    w_df[('roughness_length', 0)] = 0.15 
    w_df[('temperature', 2)] = weather_df['temp_air'] + 273.15 
    w_df[('pressure', 0)] = 101325 
    
    turbine_data = {
        'turbine_type': 'E-126/4200',
        'hub_height': 135
    }
    turbine = WindTurbine(**turbine_data)
    
    mc = ModelChain(turbine).run_model(w_df)
    
    nominal_power = turbine.nominal_power # W
    num_turbines = max(1, int(capacity_mw * 1e6 / nominal_power))
    
    generation_mw = (mc.power_output * num_turbines) / 1e6
    return generation_mw

def clean_generation(generation_series, capacity_mw):
    clean_series = generation_series.interpolate(method='time', limit=2)
    clean_series = clean_series.fillna(0)
    clean_series = clean_series.clip(lower=0, upper=capacity_mw)
    return clean_series

def main():
    plants = [
        {
            'raw_id': 'pavagada_solar_1',
            'type': 'solar_utility',
            'capacity_mw': 50.0,
            'lat': 14.1,
            'lon': 77.2
        },
        {
            'raw_id': 'blr_rooftop_cluster',
            'type': 'solar_rooftop',
            'capacity_mw': 5.0,
            'lat': 12.97,
            'lon': 77.59
        },
        {
            'raw_id': 'chitradurga_wind_1',
            'type': 'wind_farm',
            'capacity_mw': 20.0,
            'lat': 14.2,
            'lon': 76.4
        }
    ]
    
    if USE_DUCKDB:
        con = duckdb.connect(DB_PATH)
    else:
        con = sqlite3.connect(DB_PATH)
        
    cursor = con.cursor() if not USE_DUCKDB else con
    
    for p in plants:
        plant_id = hash_plant_id(p['raw_id'])
        logging.info(f"Processing {p['type']} at lat={p['lat']}, lon={p['lon']}")
        
        # 1. Save metadata
        if USE_DUCKDB:
            cursor.execute("""
                INSERT OR IGNORE INTO plant_metadata (plant_id, plant_type, capacity_mw, latitude, longitude)
                VALUES (?, ?, ?, ?, ?)
            """, (plant_id, p['type'], p['capacity_mw'], p['lat'], p['lon']))
        else:
            cursor.execute("""
                INSERT OR IGNORE INTO plant_metadata (plant_id, plant_type, capacity_mw, latitude, longitude)
                VALUES (?, ?, ?, ?, ?)
            """, (plant_id, p['type'], p['capacity_mw'], p['lat'], p['lon']))
        
        # 2. Generate weather
        is_wind = (p['type'] == 'wind_farm')
        weather_df = generate_synthetic_weather(p['lat'], p['lon'], year=2025, is_wind_site=is_wind)
        
        weather_records = weather_df.copy()
        weather_records['timestamp'] = weather_records['timestamp'].dt.tz_localize(None) 
        
        # 3. Insert weather
        if USE_DUCKDB:
            con.register('df_weather', weather_records)
            cursor.execute("""
                INSERT INTO raw_weather 
                SELECT * FROM df_weather
                ON CONFLICT (timestamp, latitude, longitude) DO NOTHING
            """)
        else:
            weather_records.to_sql('temp_weather', con, if_exists='replace', index=False)
            cursor.execute("""
                INSERT OR IGNORE INTO raw_weather (timestamp, latitude, longitude, ghi, dni, dhi, temp_air, wind_speed, wind_direction)
                SELECT timestamp, latitude, longitude, ghi, dni, dhi, temp_air, wind_speed, wind_direction FROM temp_weather
            """)
            
        # 4. Simulate generation
        if p['type'] in ['solar_utility', 'solar_rooftop']:
            gen_series = simulate_solar_pvwatts(weather_df, p['lat'], p['lon'], p['capacity_mw'], is_rooftop=(p['type']=='solar_rooftop'))
        else:
            gen_series = simulate_wind(weather_df, p['capacity_mw'])
            
        # 5. Clean pipeline
        clean_gen = clean_generation(gen_series, p['capacity_mw'])
        
        gen_df = pd.DataFrame({
            'timestamp': weather_records['timestamp'],
            'plant_id': plant_id,
            'generation_mwh': clean_gen.values
        })
        
        # 6. Save generation
        if USE_DUCKDB:
            con.register('df_gen', gen_df)
            cursor.execute("""
                INSERT INTO cleaned_generation 
                SELECT * FROM df_gen
                ON CONFLICT (timestamp, plant_id) DO UPDATE SET generation_mwh = EXCLUDED.generation_mwh
            """)
        else:
            gen_df.to_sql('temp_gen', con, if_exists='replace', index=False)
            cursor.execute("""
                INSERT INTO cleaned_generation (timestamp, plant_id, generation_mwh)
                SELECT timestamp, plant_id, generation_mwh FROM temp_gen
                WHERE True
                ON CONFLICT(timestamp, plant_id) DO UPDATE SET generation_mwh=excluded.generation_mwh;
            """)
        
        if not USE_DUCKDB:
            con.commit()
            
        missing_pct = gen_df['generation_mwh'].isna().mean() * 100
        logging.info(f"Completed {p['type']}. Missing values: {missing_pct:.2f}%")

    if USE_DUCKDB:
        res = cursor.execute("SELECT plant_id, count(*) as count, sum(case when generation_mwh is null then 1 else 0 end) as missing FROM cleaned_generation GROUP BY plant_id").df()
    else:
        res = pd.read_sql_query("SELECT plant_id, count(*) as count, sum(case when generation_mwh is null then 1 else 0 end) as missing FROM cleaned_generation GROUP BY plant_id", con)
        
    logging.info("\nGeneration records summary:")
    print(res)
    
    con.close()

if __name__ == "__main__":
    main()
