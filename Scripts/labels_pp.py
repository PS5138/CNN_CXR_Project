import pandas as pd

x = pd.read_csv('/Users/parivrudhsharma/Desktop/Desktop/Imperial College London/MSc Health Data Analytics and Machine Learning/Modules/Machine Learning/ML_Project/Data/Data_Entry_2017_v2020.csv')

################### How many unique items are there in the "Finding Labels" column? ###################
# num_unique = x["Finding Labels"].nunique()   # returns the count of unique items
# print("Number of unique items:", num_unique) # 836
# print(x["Finding Labels"].value_counts())
######################################################################################################################################

################### Is there a situation where Atelactasis|Infiltration is different from Infiltration|Atelactasis? ###################
# counts = x["Finding Labels"].value_counts()
# Print the counts for the specific categories
# print("Atelectasis|Infiltration:", counts.get("Atelectasis|Infiltration", 0))
# print("Infiltration|Atelectasis:", counts.get("Infiltration|Atelectasis", 0))
# Ok good news, we don't have to worry about the order of the labels
######################################################################################################################################

# Now the issue is that radiologists often use different names for the same thing, and the published paper on this dataset also noted this. 
# Ignore for now...

