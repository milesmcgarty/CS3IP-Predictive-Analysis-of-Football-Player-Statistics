# datasetinformation.py      Dataset preprocessing documentation

# This file documents the preprocessing decisions applied to the raw FBref data to produce the final modelling dataset used across all project scripts

# Raw source:    fbref_big5_final_clean.csv   collected via the worldfootballR R package, which aggregates FBref data across the Big 5 European leagues

# Final modelling dataset:     fbref_FinalModel_no2017.csv



# Preprocessing decisions:

#   1. 2017 season excluded
      
# FBref's xG data coverage for 2017 was incomplete across leagues,  resulting in a high proportion of missing values
# Including it would have required imputing xG for a large portion of rows, which was considered too unreliable for a core prediction feature


#   2. Rows filtered to outfield players with > 90 minutes played

# Players with very few minutes are unlikely to produce meaningful xG values and would introduce noise into the model



#   3. Target variables engineered via seasonal shift

# xG_Next = xG shifted forward by one season per player
# Goals_Next = Goals shifted forward by one season per player
# Rows where next-season targets are unavailable (e.g. the final season in the dataset) are dropped during model training.



#   4. Final feature set selected to remove collinear and low-variance columns

#      Final features: Age, Minutes, xG, Shots, xA, Touches_PenArea
#      Removed: npxG, xA_per90, and other derived per-90 metrics that were
#      highly correlated with the retained features.
