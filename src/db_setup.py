import os
try:
    import duckdb
    USE_DUCKDB = True
except ImportError:
    import sqlite3
    USE_DUCKDB = False

DB_PATH = 'energy_data.db' if not USE_DUCKDB else 'energy_data.duckdb'

def setup_db():
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
        
    if USE_DUCKDB:
        con = duckdb.connect(DB_PATH)
    else:
        con = sqlite3.connect(DB_PATH)
        
    cursor = con.cursor() if not USE_DUCKDB else con
    
    # Plant Metadata
    cursor.execute("""
        CREATE TABLE plant_metadata (
            plant_id VARCHAR PRIMARY KEY,
            plant_type VARCHAR,
            capacity_mw DOUBLE,
            latitude DOUBLE,
            longitude DOUBLE
        )
    """)
    
    # Raw Weather
    cursor.execute("""
        CREATE TABLE raw_weather (
            timestamp TIMESTAMP,
            latitude DOUBLE,
            longitude DOUBLE,
            ghi DOUBLE,
            dni DOUBLE,
            dhi DOUBLE,
            temp_air DOUBLE,
            wind_speed DOUBLE,
            wind_direction DOUBLE,
            PRIMARY KEY (timestamp, latitude, longitude)
        )
    """)
    
    # Cleaned Generation
    cursor.execute("""
        CREATE TABLE cleaned_generation (
            timestamp TIMESTAMP,
            plant_id VARCHAR,
            generation_mwh DOUBLE,
            PRIMARY KEY (timestamp, plant_id),
            FOREIGN KEY (plant_id) REFERENCES plant_metadata (plant_id)
        )
    """)
    
    if not USE_DUCKDB:
        con.commit()
    
    print(f"Database schema created successfully at {DB_PATH} using {'DuckDB' if USE_DUCKDB else 'SQLite'}")
    con.close()

if __name__ == "__main__":
    setup_db()
