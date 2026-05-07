from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import uvicorn
import datetime
import numpy as np

from combiner import EnsembleCombiner

app = FastAPI(
    title="Renewable Generation Forecasting API",
    description="Unified API combining LightGBM and TFT forecasts for Solar and Wind assets.",
    version="1.0.0"
)

combiner = EnsembleCombiner()

# Models for OpenAPI documentation
class HourlyForecast(BaseModel):
    timestamp: str
    horizon_hours: int
    p10_mw: float
    p50_mw: float
    p90_mw: float
    w_lgb: float
    w_tft: float
    top_drivers: List[str]

class ForecastResponse(BaseModel):
    id: str
    type: str
    forecasts: List[HourlyForecast]

# Mock database of plants for prototype
PLANTS = {
    'pavagada_solar_1': {'type': 'solar_utility', 'capacity_mw': 50.0},
    'blr_rooftop_cluster': {'type': 'solar_rooftop', 'capacity_mw': 5.0},
    'chitradurga_wind_1': {'type': 'wind_farm', 'capacity_mw': 20.0}
}

def generate_mock_forecasts(capacity_mw, is_wind, hours):
    # This simulates highly optimized O(1) inference from models loaded in memory
    forecasts = []
    base_time = datetime.datetime.now().replace(minute=0, second=0, microsecond=0)
    
    for h in range(1, hours + 1):
        target_time = base_time + datetime.timedelta(hours=h)
        
        # Simulate weather
        hour_of_day = target_time.hour
        is_day = 6 <= hour_of_day <= 18
        is_clear_sky = np.random.random() > 0.3 if is_day else False
        
        # Simulated base generation (Capacity factor)
        if not is_wind:
            cf = np.sin(np.pi * (hour_of_day - 6) / 12) if is_day else 0.0
            cf = max(0, min(1, cf * (1 if is_clear_sky else 0.4)))
        else:
            cf = np.random.uniform(0.1, 0.6)
            
        # Simulate LightGBM and TFT outputs
        lgb_pred = {'p10': max(0, cf - 0.05), 'p50': cf, 'p90': min(1.0, cf + 0.05)}
        tft_pred = {'p10': max(0, cf - 0.07), 'p50': cf + np.random.normal(0, 0.02), 'p90': min(1.0, cf + 0.08)}
        
        combined_cf = combiner.combine_forecasts(lgb_pred, tft_pred, h, is_clear_sky)
        
        drivers = ["wind_speed", "cf_lag_24", "latitude"] if is_wind else ["ghi", "solar_power_proxy", "hour_cos"]
        
        forecasts.append(HourlyForecast(
            timestamp=target_time.isoformat(),
            horizon_hours=h,
            p10_mw=max(0.0, round(combined_cf['p10'] * capacity_mw, 2)),
            p50_mw=max(0.0, round(combined_cf['p50'] * capacity_mw, 2)),
            p90_mw=max(0.0, round(combined_cf['p90'] * capacity_mw, 2)),
            w_lgb=combined_cf['w_lgb'],
            w_tft=combined_cf['w_tft'],
            top_drivers=drivers
        ))
        
    return forecasts

@app.get("/forecast/plant/{plant_id}", response_model=ForecastResponse)
def get_plant_forecast(plant_id: str):
    """Day-ahead (24h) forecast for a specific plant."""
    if plant_id not in PLANTS:
        raise HTTPException(status_code=404, detail="Plant not found")
        
    plant = PLANTS[plant_id]
    is_wind = plant['type'] == 'wind_farm'
    
    forecasts = generate_mock_forecasts(plant['capacity_mw'], is_wind, hours=24)
    
    return ForecastResponse(id=plant_id, type="plant", forecasts=forecasts)

@app.get("/forecast/cluster/{cluster_name}", response_model=ForecastResponse)
def get_cluster_forecast(cluster_name: str):
    """Day-ahead (24h) forecast aggregated for a cluster."""
    matching_plants = [p for pid, p in PLANTS.items() if p['type'] == cluster_name]
    if not matching_plants:
         raise HTTPException(status_code=404, detail="Cluster/Plant Type not found")
         
    total_capacity = sum(p['capacity_mw'] for p in matching_plants)
    is_wind = cluster_name == 'wind_farm'
    
    forecasts = generate_mock_forecasts(total_capacity, is_wind, hours=24)
    
    return ForecastResponse(id=cluster_name, type="cluster", forecasts=forecasts)

@app.get("/forecast/intraday/{plant_id}", response_model=ForecastResponse)
def get_intraday_forecast(plant_id: str):
    """Short-term (6h) high-confidence intraday forecast."""
    if plant_id not in PLANTS:
        raise HTTPException(status_code=404, detail="Plant not found")
        
    plant = PLANTS[plant_id]
    is_wind = plant['type'] == 'wind_farm'
    
    forecasts = generate_mock_forecasts(plant['capacity_mw'], is_wind, hours=6)
    
    return ForecastResponse(id=plant_id, type="intraday", forecasts=forecasts)

if __name__ == "__main__":
    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=True)
