import pandas as pd
import numpy as np

# --- Main Function ---
def select_optimal_portfolio(signals_df, n_long_positions, k_short_positions, m_long_opt_positions, l_short_opt_positions, target_deltas):
    """
    Selects optimal portfolios by treating futures and options independently.
    """
    if signals_df.empty:
        return {}, {}, {}, {}



    is_option = signals_df['ticker'].str.contains(r'(?:_CE_|_PE_|_CALL_|_PUT_)', case=False, regex=True)
    is_future = ~is_option
    # --- Pre-filter the data into four independent groups ---
    long_futures_signals = signals_df[is_future & (signals_df['signal_descriptor'] > 0)].copy()
    short_futures_signals = signals_df[is_future & (signals_df['signal_descriptor'] < 0)].copy()
    
    long_options_signals = signals_df[is_option & (signals_df['signal_descriptor'] > 0)].copy()
    short_options_signals = signals_df[is_option & (signals_df['signal_descriptor'] < 0)].copy()


    # --- Run the selection process on each independent group ---
    long_portfolio = _select_long_portfolio(long_futures_signals, n_long_positions)
    short_portfolio = _select_short_portfolio(short_futures_signals, k_short_positions)
    
    long_opt_portfolio = _select_long_options_portfolio(long_options_signals, m_long_opt_positions, target_deltas)
    short_opt_portfolio = _select_short_options_portfolio(short_options_signals, l_short_opt_positions, target_deltas)

    return long_portfolio, short_portfolio, long_opt_portfolio, short_opt_portfolio

# --- Helper Functions for Futures (Your Original Logic) ---

def _select_long_portfolio(long_futures_signals, n_long_positions):
    """Selects optimal long FUTURES portfolio based on ATR-adjusted signal."""
    if long_futures_signals.empty:
        return {}

    long_signals_sorted = long_futures_signals.nlargest(n_long_positions, 'signal_descriptor')

    scores = []
    for _, row in long_signals_sorted.iterrows():
        atr = row.get('ATR', 0.02 * row['Close'])
        atr_pct = atr / row['Close'] if row['Close'] > 0 else 0.02
        base_score = row['signal_descriptor'] / (1 + max(atr_pct, 0.02))
        scores.append(base_score)
    
    total_score = sum(scores)
    if total_score == 0: return {}
    
    weights = [score / total_score for score in scores]
    portfolio = {row['ticker']: weight for (_, row), weight in zip(long_signals_sorted.iterrows(), weights)}
    
    return portfolio

def _select_short_portfolio(short_futures_signals, k_short_positions):
    """Selects optimal short FUTURES portfolio based on ATR-adjusted signal."""
    if short_futures_signals.empty:
        return {}

    short_signals_sorted = short_futures_signals.nsmallest(k_short_positions, 'signal_descriptor')
    
    scores = []
    for _, row in short_signals_sorted.iterrows():
        atr = row.get('ATR', 0.02 * row['Close'])
        atr_pct = atr / row['Close'] if row['Close'] > 0 else 0.02
        base_score = abs(row['signal_descriptor'] / (1 + max(atr_pct, 0.02)))
        scores.append(base_score)
        
    total_score = sum(scores)
    if total_score == 0: return {}

    weights = [score / total_score for score in scores]
    portfolio = {row['ticker']: weight for (_, row), weight in zip(short_signals_sorted.iterrows(), weights)}
    
    return portfolio

# --- Helper Functions for Options (New Independent Logic) ---

def _select_long_options_portfolio(long_options_signals, m_long_opt_positions, target_deltas):
    """Selects optimal long OPTIONS portfolio using a composite score."""
    if long_options_signals.empty:
        return {}
    
    # Calculate a composite score for each option
    scores = []
    for _, row in long_options_signals.iterrows():
        delta = row.get('delta', 1.0)
        signal = row['signal_descriptor']
        
        # 1. Find the difference to the nearest target delta
        delta_diff = min([abs(delta - td) for td in target_deltas])
        
        # 2. Create a composite score: higher signal is better, smaller delta_diff is better.
        # Adding a small epsilon to the denominator to avoid division by zero.
        score = signal / (1 + delta_diff + 1e-6)
        scores.append(score)
        
    long_options_signals['composite_score'] = scores
    
    # Sort by the new composite score and select the top M positions
    top_options = long_options_signals.nlargest(m_long_opt_positions, 'composite_score')
    
    # Normalize weights based on the composite score
    total_score = top_options['composite_score'].sum()
    if total_score == 0: return {}

    final_portfolio = {row['ticker']: row['composite_score'] / total_score for _, row in top_options.iterrows()}
    return final_portfolio


def _select_short_options_portfolio(short_options_signals, l_short_opt_positions, target_deltas):
    "Selects optimal short OPTIONS portfolio using a composite score."
    if short_options_signals.empty:
        return {}
        
    scores = []
    for _, row in short_options_signals.iterrows():
        # For Puts, we care about the absolute value of delta
        delta = abs(row.get('delta', -1.0))
        # For short signals, a more negative number is better, so we use abs() for scoring
        signal = abs(row['signal_descriptor'])
        
        delta_diff = min([abs(delta - td) for td in target_deltas])
        score = signal / (1 + delta_diff + 1e-6)
        scores.append(score)
        
    short_options_signals['composite_score'] = scores
    
    top_options = short_options_signals.nlargest(l_short_opt_positions, 'composite_score')
    
    total_score = top_options['composite_score'].sum()
    if total_score == 0: return {}

    final_portfolio = {row['ticker']: row['composite_score'] / total_score for _, row in top_options.iterrows()}
    return final_portfolio