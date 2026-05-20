import numpy as np

def calculate_threshold_metrics(genuine_scores, imposter_scores, start=0.40, end=0.80, step=0.01):
    """
    Calculates FAR, FRR, and finds the Equal Error Rate (EER) threshold.
    """
    genuine_scores = np.array(genuine_scores)
    imposter_scores = np.array(imposter_scores)
    
    thresholds = np.arange(start, end + step, step)
    
    results = []
    
    for t in thresholds:
        # FAR = (Imposters above threshold) / (Total Imposters)
        far = np.sum(imposter_scores >= t) / len(imposter_scores) if len(imposter_scores) > 0 else 0.0
        
        # FRR = (Genuine users below threshold) / (Total Genuine users)
        frr = np.sum(genuine_scores < t) / len(genuine_scores) if len(genuine_scores) > 0 else 0.0
        
        diff = abs(far - frr)
        results.append({
            'threshold': t,
            'far': far,
            'frr': frr,
            'diff': diff
        })
        
    # Find the threshold where FAR and FRR are nearly equal (minimum difference)
    best_result = min(results, key=lambda x: x['diff'])
    
    return best_result, results

if __name__ == "__main__":
    # Placeholder for user's data
    genuine_matches = [] # Insert user data here
    imposter_matches = [] # Insert user data here
    
    if genuine_matches and imposter_matches:
        optimal, all_results = calculate_threshold_metrics(genuine_matches, imposter_matches)
        
        print(f"Optimal Threshold (EER): {optimal['threshold']:.2f}")
        print(f"FAR at optimal: {optimal['far']:.4f}")
        print(f"FRR at optimal: {optimal['frr']:.4f}")
        print("\nConfig Dictionary:")
        
        config_dict = {
            "FACE_MATCH_THRESHOLD": round(optimal['threshold'], 2),
            "METRIC_TYPE": "COSINE",
            "EMBEDDING_DIM": 512,
            "NOTES": f"EER calibrated. FAR: {optimal['far']:.4f}, FRR: {optimal['frr']:.4f}"
        }
        
        import pprint
        pprint.pprint(config_dict)
    else:
        print("Please provide the genuine and imposter match score lists.")
