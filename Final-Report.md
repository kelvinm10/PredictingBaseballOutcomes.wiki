# Database and Prediction Goals
The dataset being used is the baseball.sql database, which contains a multitude of different tables encoding data from the MLB seasons of 2008 - 2012. I am attempting to predict the binary response of whether or not the home team will win (located in the "boxscore" table). The source dataset contains many different basic statistics of batters and pitchers on every team from every game from 2008 - 2012. In order to build a moderately effective predictive model, data transformations, feature engineering, and feature analysis were leveraged. 

# Data Transformations
The tables I used for constructing features and building the models include the following: boxscore, game, pitcher_counts, team_pitching_counts, and team_batting_counts. I constructed all of the features in sql using mariadb and loaded the final tables into python through sqlalchemy. In terms of data cleaning, not much cleaning was needed because the data was for the most part already moderately clean. Some of the transformations I needed to implement included encoding the response variable from a string ("H" or "A") to an integer (H = 1, A = 0). Because most of my features were rolling values, there were some null values corresponding to the the first few rows of the data. This is because in these rows, there is no data before these games, and thus the rolling features are not able to access the past games. For these rows (about 20) I simply dropped them, as the size of the entire dataset (~ 16,000) allows for this decision. In the end, I ended up with 2 different dataframes loaded from sql: 
1) final_individual_features - contains all of the features created for both the home and away teams/ pitchers
2) final_diff_features - contains the **difference** between the home and away teams/ pitchers features

After feature engineering and modeling for both of these approaches, I chose the 2nd approach as my final approach, as it provided more meaningful features and higher accuracies across the board in modeling.

# Feature Engineering & Analysis
I constructed 17 different features in order to attempt to capture an advantage for either the home or away team for every game. These features include the following: 10 game rolling strikeouts per 9, historic strikeouts per 9, 10 game rolling HR per 9, historic HR per 9, 10 game rolling hits per 9, historic hits per 9, 10 game rolling opponent's batting average, historic opponent's batting average, 10 game rolling FIP, 10 game rolling strikeouts:BB ratio, 10 game rolling WHIP, 20 game rolling bullpen WHIP, 10 game rolling team batting avg, 20 game rolling avg runs scored, 20 game rolling avg runs allowed, season rolling win percentage, a day or night game feature which 1 = night, 0 = day, a temperature difference, which is the temperature difference from the previous game, and lastly, a wind difference which is the difference in wind speed from the previous speed. Most of these features turned out to be not very useful, which was somewhat surprising to me, but others were somewhat helpful.

## "Bad" Features
All of the "historic" features were not good features, as they all had high p and t values and also ranked at the bottom of most of the feature importance rankings. This was somewhat surprising to me, because most really good pitchers also have really good "historic" statistics, which I thought would be good in predicting single game results, but it turns out this was not the case. Baseball is a "hot" and "cold" game, meaning that even very good players go through stretches of times where they are not performing well, which may explain why these features are performing poorly. This was my justification for creating the rolling features in order to possibly capture some of these hot and cold streaks, and for the most part, these rolling features did perform better than the historic ones. Also the temperature difference and wind difference proved to be not a good feature, which is what I expected, as I wouldn't suspect temperature differences and/or wind speed differences to have much of an effect on predicting who would win a game. Surprisingly though, wind_difference for the home team was a pretty good feature in terms of the weighted DMR, but not so much for the other rankings, which I found interesting and examined the plot further shown below. Below are some of the difference with mean of response plots on some of these "bad" features. As you can see, there is no clear pattern for both with respect to the bins, which is why they are not performing very well. For some reason, the wind_diff_home plot is performing moderately well, and the plot shows an interesting potential "knot" point around the predictor bin of 0 which I plan on exploring further in the future.

<img src="https://github.com/kelvinm10/BDA_696/blob/final/Assignments/figures/historic_h9_diff_dmr.png">
<img src="https://github.com/kelvinm10/BDA_696/blob/final/Assignments/figures/wind_diff_home_dmr.png">

<img src="https://github.com/kelvinm10/BDA_696/blob/final/Assignments/figures/FeatureRankingsTop.png">
<img src="https://github.com/kelvinm10/BDA_696/blob/final/Assignments/figures/FeatureRankingsBottom.png">


## "Good" Features
The features that performed the best are the following: 10 game rolling FIP, rolling strikeouts per 9, rolling hits per 9, rolling opponent's batting average, rolling WHIP, team_win_percentage and rolling_bullpen_whip. Some of these features were highly correlated with one another (as seen below), so I had to drop the following features: rolling_k9_diff, historic_k9_diff, and historic_hr9_diff. My criteria for dropping was to simply drop the feature with the lowest "importance score" considering the weighted and unweighted Difference with mean of response score. Below is the correlation matrix with all of the best performing features as well as the DMR plots of some of these features. In the rolling k9_diff (10 game rolling strikeouts per 9 difference), you can see a pretty clear increase in the difference with mean of response as you go from the first to the last bin where most of the data is. The same is true for the rolling_kbb_diff (10 game rolling strikeouts to walks ratio), as there is a slight increase as the bins increase. Lastly in the rolling_10_fip_diff (rolling 10 game FIP difference), you can see a steady decrease in the difference of mean of response where the bins are most prominent. These trends further support the rankings in that these were the best features.

<img src="https://github.com/kelvinm10/BDA_696/blob/final/Assignments/figures/corrMatrixSig.png">
<img src="https://github.com/kelvinm10/BDA_696/blob/final/Assignments/figures/rolling_k9_diff_DMR.png">
<img src="https://github.com/kelvinm10/BDA_696/blob/final/Assignments/figures/rolling_fip_diff_DMR.png">
<img src="https://github.com/kelvinm10/BDA_696/blob/final/Assignments/figures/rolling_kbb_diff_DMR.png">


## Models
Using these "good" features I built a Support vector Classifier, Logistic Regression, and Random Forest for **both** of the dataframes described earlier (individual features and difference between features) as seen in the results below, the difference between the features performed the best. It should also be noted that as seen in the confusion matrices below for the support vector classifier, it is not predicting an away win often, and sometimes only predicting home team wins, which is obviously problematic and is something that I will explore in the future. Because of this, the tuned (using RandomizedSearchCV) logistic regression seems to be working best for the difference in features dataset, and the tuned random forest for the individual features dataset. To get these results, I performed a train/test split where the year 2012 was my test set,. and all other years were part of the training set. 5 fold Cross validation was also implemented when tuning each of the models through RandomizedSearchCV. 

difference of features

<img src="https://github.com/kelvinm10/BDA_696/blob/final/Assignments/figures/Diff_filtered_results.png">

individual features

<img src="https://github.com/kelvinm10/BDA_696/blob/final/Assignments/figures/individualFilteredresults.png">

Logistic Regression Difference of features ROC

<img src="https://github.com/kelvinm10/BDA_696/blob/final/Assignments/figures/LogitRocDiffFiltered.png">

Random Forest Difference of Features ROC

<img src="https://github.com/kelvinm10/BDA_696/blob/final/Assignments/figures/rfRocDiffFiltered.png">

SVC Difference of Features ROC

<img src="https://github.com/kelvinm10/BDA_696/blob/final/Assignments/figures/svcDiffFiltered.png">

Logistic Regression Individual Features ROC

<img src="https://github.com/kelvinm10/BDA_696/blob/final/Assignments/figures/LogitRocIndividualFiltered.png">


Random Forest Individual Features ROC

<img src="https://github.com/kelvinm10/BDA_696/blob/final/Assignments/figures/rfRocIndividualFiltered.png">


SVC Individual Features ROC

<img src="https://github.com/kelvinm10/BDA_696/blob/final/Assignments/figures/svcRocIndividualFiltered.png">


As you can see from the ROC curves and the accuracies of the models, these models are not the best, as only correctly predicting 54 - 55% of the winners in each game is not very effective. 


## Conclusion
In the end, the best model not including the SVC due to its bias towards the home team was the Logistic Regression model for the difference of features dataframe. This model had an accuracy of about 54% which is not great, but with further feature engineering and analysis, this accuracy could possibly go up. It seems as if no matter what features I created the models still did not perform too well, suggesting that predicting who will win a particular game is a hard problem and may require even more statistics not provided in the baseball database. In my free time in the future, I will continue to build more features and attempt to get the models to perform better. I may also continue to add more models and create different dataframes with different transformations in order to compare if these transformations have any effect on the feature importances and accuracy numbers.  










