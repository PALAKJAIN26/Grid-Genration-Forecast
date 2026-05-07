import logging

class EnsembleCombiner:
    def __init__(self):
        logging.info("Initializing Adaptive Ensemble Combiner...")

    def get_dynamic_weights(self, horizon_hours, is_clear_sky):
        """
        Adaptive weighted combiner logic.
        LightGBM weight ^ on 0-6h horizons and clear-sky conditions.
        TFT weight ^ on 6-48h and complex weather transitions.
        """
        w_lgb = 0.5
        w_tft = 0.5
        
        # Rule 1: 0-6h horizon favors LightGBM
        if horizon_hours <= 6:
            w_lgb += 0.2
            w_tft -= 0.2
            
        # Rule 2: Clear sky favors LightGBM (less complex sequence memory needed)
        if is_clear_sky:
            w_lgb += 0.1
            w_tft -= 0.1
            
        # Rule 3: 6-48h + Not Clear Sky favors TFT
        if horizon_hours > 6 and not is_clear_sky:
            w_tft += 0.2
            w_lgb -= 0.2
            
        # Normalize
        total = w_lgb + w_tft
        return w_lgb / total, w_tft / total

    def combine_forecasts(self, lgb_forecast, tft_forecast, horizon_hours, is_clear_sky):
        w_lgb, w_tft = self.get_dynamic_weights(horizon_hours, is_clear_sky)
        
        combined = {
            'p10': round(lgb_forecast['p10'] * w_lgb + tft_forecast['p10'] * w_tft, 4),
            'p50': round(lgb_forecast['p50'] * w_lgb + tft_forecast['p50'] * w_tft, 4),
            'p90': round(lgb_forecast['p90'] * w_lgb + tft_forecast['p90'] * w_tft, 4),
            'w_lgb': round(w_lgb, 2),
            'w_tft': round(w_tft, 2)
        }
        
        # Ensure bounds logic holds mathematically
        combined['p10'] = min(combined['p10'], combined['p50'])
        combined['p90'] = max(combined['p90'], combined['p50'])
        
        return combined
