"""Feature engineering shared by training and serving.

Every feature here must be computable at prediction time from data available
at that moment. Training and serving call the SAME functions, so features
cannot silently differ between the two (training/serving skew).
"""
