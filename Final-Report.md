# Database and Prediction Goals
The dataset being used is the baseball.sql database, which contains a multitude of different tables encoding data from the MLB seasons of 2008 - 2012. I am attempting to predict the binary response of whether or not the home team will win (located in the "boxscore" table). The source dataset contains many different basic statistics of batters and pitchers on every team from every game from 2008 - 2012. In order to build a moderately effective predictive model, data transformations, feature engineering, and feature analysis were leveraged. 

# Data Transformations
The tables I used for constructing features and building the models include the following: boxscore, game, pitcher_counts, team_pitching_counts, and team_batting_counts. I constructed all of the features in sql using mariadb and loaded the final tables into python through sqlalchemy. In terms of data cleaning, not much cleaning was needed because the data was for the most part already moderately clean. Some of the transformations I needed to implement included encoding the response variable from a string ("H" or "A") to an integer (H = 1, A = 0). Because most of my features were rolling values, there were some null values corresponding to the the first few rows of the data. This is because in these rows, there is no data before these games, and thus the rolling features are not able to access the past games. For these rows (about 20) I simply dropped them, as the size of the entire dataset (~ 16,000) allows for this decision. In the end, I ended up with 2 different dataframes loaded from sql: 
1) final_individual_features - contains all of the features created for both the home and away teams/ pitchers
2) final_diff_features - contains the **difference** between the home and away teams/ pitchers features

# Feature Engineering & Analysis
I constructed 17 different features in order to attempt to capture an advantage for either the home or away team for every game. These features include the following: 10 game rolling strikeouts per 9, historic strikeouts per 9, 10 game rolling HR per 9, historic HR per 9, 10 game rolling hits per 9, historic hits per 9, 10 game rolling opponent's batting average, historic opponent's batting average, 10 game rolling FIP, 10 game rolling strikeouts:BB ratio, 10 game rolling WHIP, 20 game rolling bullpen WHIP, 10 game rolling team batting avg, 20 game rolling avg runs scored, 20 game rolling avg runs allowed, season rolling win percentage, a day or night game feature which 1 = night, 0 = day, a temperature difference, which is the temperature difference from the previous game, and lastly, a wind difference which is the difference in wind speed from the previous speed. Most of these features turned out to be not very useful, which was somewhat surprising to me, but others were somewhat helpful.

## "Bad" Features
All of the "historic" features were not good features, as they all had high p and t values and also ranked at the bottom of most of the feature importance rankings. This was somewhat surprising to me, because most really good pitchers also have really good "historic" statistics, which I thought would be good in predicting single game results, but it turns out this was not the case. Baseball is a "hot" and "cold" game, meaning that even very good players go through stretches of times where they are not performing well, which may explain why these features are performing poorly. This was my justification for creating the rolling features in order to possibly capture some of these hot and cold streaks, and for the most part, these rolling features did perform better than the historic ones. Also the temperature difference and wind difference proved to be not a good feature, which is what I expected, as I wouldn't suspect temperature differences and/or wind speed differences to have much of an effect on predicting who would win a game.
[[https://github.com/kelvinm10/BDA_696/blob/final/Assignments/figures/historic_h9_diff_dmr.png|alt=historic hits per 9]]


##`` "Good" Features
The features that performed the best are the following: 10 game rolling FIP, rolling strikeouts per 9, rolling hits per 9, rolling opponent's batting average, rolling WHIP, team_win_percentage and rolling_bullpen_whip









