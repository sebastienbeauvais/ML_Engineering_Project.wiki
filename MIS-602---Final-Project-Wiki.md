This wiki page lays out documentation for the final project in the BDA602 Machine Learning Engineering class offered at San Diego State University.

On this page we will cover:
* The goal of the project
* What was done
* Issues/bugs and how they were fixed
* Key takeaways

# The Goal
Over the course of MIS602, Prof. Pierret taught us about machine learning, feature engineering, and much more. This project is a culmination of all the newfound skills acquired and put to the test. For this project our goal was to predict whether a the home team wins or loses the game at hand.

# What Was Done
## Database
The first step for this project was setting up a database to eventually pull our features from. Using [MariaDB](https://mariadb.org/), our command line terminal, and [Datagrip](https://www.jetbrains.com/datagrip/), we where able to download the baseball database and start running queries. To download the database you can run the following commands:<br>
```bash
wget teaching.mrsharky.com/data/baseball.sql.tar.gz
tar -xvzf baseball.sql.tar.gz

mysql -u root -p -e "CREATE DATABASE baseball"
mysql -u root -p baseball < baseball.sql
```
This will create a database called 'baseball' in your mariadb environment. <br>
**NOTE: When creating the database it may take several minutes**

## SQL
Before creating features we need to understand how to use our database. You can opt to use this database from the terminal or connect it to a GUI (I chose to use Datagrip, but there are many other great options such as [DBeaver](https://dbeaver.io/))

### Terminal or GUI?
Once you have MariaDB installed you can enter the database by typing 'mysql' into the terminal. Once you are in type 'USE database_name;' to select a database you will be using. In the example below I chose to use the 'baseball' database we downloaded earlier.
```bash
C:\User> mysql
```
```SQL
mysql> USE baseball;
```
Using the terminal is great and all, but for efficiency sake I would strongly suggest switching to a GUI. There are many free and paid options, I just happened to choose Datagrip. For helping connecting your database to a GUI, here is a link for Datagrip and DBeaver:
* [Connecting Datagrip to a MariaDB database](https://www.jetbrains.com/help/datagrip/mariadb.html)
* [Connecting DBeaver to a MariaDB database](https://www.cdata.com/kb/tech/mariadb-jdbc-dbvr.rst)

### Querying and Creating Features
At this point, you should have your environment for querying data setup. The first step is to decide how you will connect each table in the database to one another, ultimately resulting in a single table with all the features you have built. To calculate baseball statistics you can use this page: [Baseball statistics](https://en.wikipedia.org/wiki/Baseball_statistics)

### Features - General Statistics Calculated
#### Batting
* Batting Average (Hits/At Bats)
* Strikeout to Hit Ratio (Strikeouts/Hits)
* Home Run to Hit Ratio (Home Runs/ Hits)
* Base on Balls to Strikeout Ratio (Walk/Strikeout)
* Batting Average on Balls in Play (Hits - Home Runs)/(At Bats - Home Runs - Strikeouts + Sacrifice Fly)
#### Pitching
* Hits to Strikeout Ratio
* Strikeout to Walk Ratio (Strikeout/Walks)
* On Base Percentage (Hits + Walks + Hit By Pitch)/(At Bats + Walks + Hit By Pitch + Sacrifice Fly)

The reason for adding these features to the model is in simple part due to formula simplicity/data availability. I know very little about baseball and its statistics and picked features based on the data available to me.

### Features - Creating Tables
#### Home Team Wins
I went ahead and started with a table called 'home_team_wins'. The reason I wanted to create this table first was so when I am joining future tables with each other, the game will match up with the corresponding game_id from this table specifically.

#### Home Team Stats
Next I wanted to gather some home team stats. Using the 'game', 'team_batting_counts', and our recently created 'home_team_wins' tables I created several basic batting statistics and called it 'home_batting_stats'. I did the same using the 'team_pitching_counts' table and named the table 'home_pitching_stats'. At this point you may be asking why I created two separate tables rather than just running a single query with an extra JOIN statement. The reasoning is speed. When running the extra JOIN between 'team_batting_counts' and 'team_pitching_counts' my query was taking several minutes whereas creating individual tables and performing a LEFT JOIN later was a few seconds. 

#### Away Team Stats
Similar to Home Team Stats, I needed to calculate the away team stats. I essentially ran the exact same queries but filtered on away team ID. This gave me the same table in length as the home team stats.

#### Features - Creating Features From Other Features
Now that we have some stats, we can start creating our features. My idea here was to taking a 20 game rolling average of each statistic pulled. This prevents the model from cheating. Essentially if you have a base variable lets say home batting average and have another variable away batting average, your model can 'cheat' its way to prediction. Since it has future data on a current game, the model can predict the outcome and thus results in a very inflated accuracy score.

```SQL
CREATE OR REPLACE TABLE baseball_feats
SELECT
    AVG(hts.home_batting_avg) OVER (PARTITION BY hts.home_team ORDER BY htw.game_id RANGE BETWEEN
    20 PRECEDING AND 1 PRECEDING) AS home_20_game_batting_avg
    ...
    ...
    , htw.HomeTeamWins
FROM
    home_team_stats hts
LEFT JOIN away_team_stats ats
ON hts.game_id = ats.game_id
LEFT JOIN home_team_wins htw
ON htw.game_id = hts.game_id
GROUP BY hts.game_id;
```
Once I had these rolling features, I decided to take it one step further and start subtracting home and away stats to see what will happen to our model.
```SQL
CREATE OR REPLACE TABLE more_baseball_feats
SELECT
    year
    , home_20_game_batting_avg
    , away_20_game_batting_avg
    ...
    ...
    , (home_20_game_batting_avg - away_20_game_batting_avg) AS diff_batting_avg
    ...
    ...
    , HomeTeamWins
FROM
    baseball_feats;
```

## Python
The next step was to create a python script that can analyze our features. The end goal of this file is to output a HTML file that has multiple tables (Continuous/Categorical Variables, Predictor Pairs, Correlation of Pairs, Brute Force of Pairs, and our model performance).

### Libraries used
Due to how many different tasks this file needs to complete, I used a lot of libraries. Below is a list of all the libraries used for this project. 
```Python
import itertools
import os
import sys
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objs as go
import sqlalchemy
from plotly.subplots import make_subplots
from sklearn import metrics, tree
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
```

### Getting Our Features Out of MariaDB
After creating all our awesome features, we need a way to grab them and put them in a dataframe in python. Luckily there is a package called [SQLAlchemy](https://www.sqlalchemy.org/) which does just that. To create a connection you'll need a database username, password, host, and the database. Once you have those set-up, you can pass these parameters into a string which will be fed into SQLAlchemy. Lastly, write your query and dump it into a dataframe.
```Python
# CONNECTING TO DB
    db_user = <USER>
    # pragma: allowlist nextline secret
    db_pass = <PASSWORD>
    db_host = "localhost"
    db_database = <DATABASE>
    # pragma: allowlist nextline secret
    connect_string = (
        f"mariadb+mariadbconnector://{db_user}:{db_pass}@{db_host}/{db_database}"
    )

    sql_engine = sqlalchemy.create_engine(connect_string)

    query = """
        SELECT
            *
        FROM
            more_baseball_feats;
    """
    df = pd.read_sql_query(query, sql_engine)
```
### A Second Way to Get Our Features (If using window functions)
This step is only needed if you are running the project in a container. Currently, the mariadbconnector does not support the latest version of mariadb running on a virtual machine (image provided by linuxserver). Luckily, there is another package that does support the latest version of mariadb. Simply install [PyMySQL](https://pymysql.readthedocs.io/en/latest/modules/connections.html) and that should remedy the OperationalError passed by SQLAlchemy. The set-up is slightly different than the example above, however we will discuss more later.
```Python
# CONNECTING TO DB

    # pragma: allowlist nextline secret
    msqldb_uri = "mariadb+pymysql://<USER>:<PASSWORD>@<CONTAINER>:<PORT>/<DATABASE>?charset=utf8mb4"
    engine = sqlalchemy.create_engine(msqldb_uri)

    query = """
        SELECT
            *
        FROM
            more_baseball_feats;
     """

    df = pd.read_sql_query(query, engine)
```

### Analyzing Our Data
With our data now in Python, we can start the basic analysis process. I went ahead and split my dataframe into categorical and continuous features, dropped all rows that contained a null value, then created a train test split on the final year in the dataset. I also created a folder to store all the graphs we will be outputting. This step is not necessary, however to keep my workspace free of clutter I have all my graphs going straight the this folder.
```Python
    # making year a category
    df = df.astype({"year": "category", "HomeTeamWins": "category"})
    # filling nan
    df = df.dropna()

    # TRAIN TEST SPLIT
    train_df = df[df["year"] != 2011]

    # test will be last year available
    test_df = df[df["year"] == 2011]

    train_df = train_df.drop(columns=["year"])
    test_df = test_df.drop(columns=["year"])

    X_train = train_df.loc[:, train_df.columns != "HomeTeamWins"]
    y_train = train_df.loc[:, train_df.columns == "HomeTeamWins"]
    y_train = y_train.values.ravel()

    X_test = test_df.loc[:, test_df.columns != "HomeTeamWins"]
    y_test = test_df.loc[:, test_df.columns == "HomeTeamWins"]

    train_cont = X_train.select_dtypes(exclude="category")

    # creating directory for graphs
    dir = "graphs"
    # parent dir
    parent_dir = os.getcwd()
    # path
    path = os.path.join(parent_dir, dir)
    try:
        os.makedirs(path, exist_ok=True)
        print("Directory '%s' created successfully" % dir)
    except OSError as error:
        print("Directory '%s' cannot be created" % dir, error)
```
Most of the data was in a well formatted schema. Temperature however was a string (78 degrees) rather than an integer (78). To clean this, I stripped the 'degrees' portion and converted the column to be an 'int'.

Now that our data is in a cleaner state, we can start creating our output tables. 
* List of Predictors (Violin Plot)
* Predictor Pairs (Pearson's R, Absolute Value of Pearson's, t-value, p-score, Linear Regression Plot)
* Brute Force (Predictor 1 + 2, Difference of Mean Response, Weighted MSE, Pearson Coefficient, Absolute Pearson, Bin Plots, 2D Bin Plots)
* Models (Accuracy, AUC)

#### Analyzing - Violin Plots
For the violin plots, I created a simple for loop that will go over each predictor and graph it using Plotly Express. From this plot, we can see the distribution pattern, and a few other metrics. In this specific example, I would judge that the predictor 'home_20_game_batting_avg" has an approximately normal distribution given how evenly proportioned the violin plot seems.

![alt text](https://github.com/sebastienbeauvais/mis_602_project/blob/final_branch/plots/violin_plot.png "Violin Plot")

#### Analyzing - Histogram Plots
To further visualize the predictor we can also draw a quick histogram plot. From here we can confirm that the predictor above does indeed have an approximately normal distribution.

![alt text](https://github.com/sebastienbeauvais/mis_602_project/blob/final_branch/plots/hist_plot.png "Histogram Plot")

#### Analyzing - Predictor Pairs
#### Correlation
Next we should take a dive into how pairs or predictors interact. To get Pearson's Correlation Coefficient you can use the '.corr()' function built into python. This will output a simple correlation matrix of all the predictors in the dataframe, but looks unattractive. You can take this a step further and get much better looking results by creating a heatmap on these values. I found the best way to do this was using Plotly Graph Objects. This library allows for a bit come control over your graphing output. The end results looks as follows:

![alt text](https://github.com/sebastienbeauvais/mis_602_project/blob/final_branch/plots/correlation_matrix.png "Correlation Plot")

From this matrix, we can quickly see which predictors have high correlation and which do not. As an example, 'diff_soh_avg' and 'home_20_game_soh_avg' have a high correlation ratio. This should be expected considering both consist of the same metrics for calculation. Inversely, 'diff_soh_avg' and 'away_20_game_soh_avg' are negatively correlated. Why is this? Shouldn't this also have high positive correlation? Well, not exactly. To me this means that the away_soh_avg is most likely lower than the home_soh_avg.

#### Linear Regression, t-values, p-scores
Now we want to see another view of this relationship between pairs. A great way to do so it through a linear plot. By doing so we can also extract t-values and p-scores to get a bit more information on the pair. In the example below, we can see a very positive linear relationship between the two predictors. Likewise, in the second linear plot it would be near impossible to tell what kind of relationship the two predictors have due to the distribution.

![alt text](https://github.com/sebastienbeauvais/mis_602_project/blob/final_branch/plots/linear_plot.png "Linear Plot")

![alt text](https://github.com/sebastienbeauvais/mis_602_project/blob/final_branch/plots/bad_linear_plot.png "Non Linear Plot")

#### Analyzing - Brute Force
The brute force table primarily focuses on how each predictor is binned and comparing the bins to the population mean. We also want to analyze how pairs of predictors brute force distributions compare. Looking at the bin plot first, we can see the distribution of the bins is somewhat normally distributed. The population mean is right around 0, and the difference of the bin mean to that of the population follows a positive linear pattern. From what I remember, this indicated that it may be a poor predictor. A great predictor will have the difference follow the bins.

As for the brute force predictor pairs, we can gather how well the pair interacts with one another. In this example, we see that as 'home_20_game_obp_avg' increases we will generally see more of the population overlap with the 'home_20_game_batting_avg' predictor.

![alt text](https://github.com/sebastienbeauvais/mis_602_project/blob/final_branch/plots/good_bin_plot.png "Bin Plot")

![alt text](https://github.com/sebastienbeauvais/mis_602_project/blob/final_branch/plots/good_brute_force.png "Brute Force Plot")

#### Analyzing - Variable Importance
Variable importance is another important step in producing strong predictive models. Aside from p-values we can use a Random Forest Regressor to calculate variable importance. From the plot below, we can quickly see which predictors add the most to our models. As a note (and I am almost certain this is incorrect) 'temp' is our strongest predictor. Prior to adding this to the model, the overall scores where actually higher. It may be how the variable was recorded or some other factor but at this time I am unsure.

![alt text](https://github.com/sebastienbeauvais/mis_602_project/blob/final_branch/plots/feature_importance.png "Feature Importance Plot")

#### Analyzing - Models
Once the bulk of analyzing is finished, we run a pipeline of models for comparison. Here I decided to run with SciKit Learns Classifaction models (Linear Regression, K-Nearest Neighbor, Support Vector Machine, Random Forest, Decision Tree, and Naive Bayes). 

#### Base Model
Our first model comparison comes from all the predictors present in the dataframe. Here we see that the Support Vector Machine (.521) was the best with Logistic Regression (.516) closely behind in terms of accuracy. The worst performing model accuracy score is the Decision Tree at a measly (.483).

![alt text](https://github.com/sebastienbeauvais/mis_602_project/blob/final_branch/plots/model1.png "Model 1")

#### Model 2 - Running The Model Without Correlated Predictors
I wanted to see if I could improve the models predictive power and so I removed highly correlate variables. For this, I dropped the a predictor in a set of pairs whos correlation was greater than .75. The predictors dropped where "home_20_game_hrh_avg", "home_20_game_soh_avg", "away_20_game_batting_avg". By dropping these predictors we improved our model marginally. Now we see that Decision Tree remains our worst model with an accuracy of (.484). Meanwhile, K-Nearest Neighbor has moved into the top spot with an accuracy of (.528).

![alt text](https://github.com/sebastienbeauvais/mis_602_project/blob/final_branch/plots/model2.png "Model 2")

#### Model 3 - Running The Model With Only Best Predictors
My last test was to run the model pipeline with only the strongest predictors. For this I looked at the Random Forest Variable Importance Chart (see above) and removed any variable under 0.02. By doing so, our model is marginally better with Random Forest having a (.534) accuracy.

![alt text](https://github.com/sebastienbeauvais/mis_602_project/blob/final_branch/plots/model3.png "Model 3")

## Docker
After having all our code running its time to throw it into a container. The purpose of this would be to ensure our program can run on ANY computer. This ultimately allows us to run repeatable research. [Docker](https://www.docker.com/) is a great tool for this, however there are others as well. Once Docker is installed, we will need to create a Dockerfile, a docker-compose file, and a bashfile. Each of these will speak to each other and fulfill a critical role.

### Dockerfile
The Dockerfile creates an environment for us to run our code. Here, you will set-up an environment, your working directory, and your environments path. In addition, this is where you can download all your requirements as well as copy over local files to your container. You should end with a CMD statement that points to your bashfile.
```Dockerfile
FROM --platform=linux/amd64 python:<YOUR PYTHON VERSION>-buster

ENV APP_HOME /app
WORKDIR $APP_HOME
ENV PYTHONPATH /

# Get necessary system packages
RUN apt-get update \
  && apt-get install --no-install-recommends --yes \
     build-essential \
     python3 \
     python3-pip \
     python3-dev \
     mariadb-client \
  && rm -rf /var/lib/apt/lists/*

# Get necessary python libraries
COPY requirements.txt .
RUN pip3 install --compile --no-cache-dir -r requirements.txt

# Copy files
COPY <YOUR FILE>.py <YOUR FILE>.py
COPY <YOUR FILE>.sql <YOUR FILE>.sql

# Running files
CMD ./<YOUR FILE>.sh
```

### Docker-compose
Docker-compose is a yaml file where we create our services that will allow a connection to our database inside the container. In this file we will have two main services. our mariadb connection and a second service that mounts the output of our files to a volume. 
```yaml
version: "3.3"

services:
  mariadb:
    # image: lscr.io/linuxserver/mariadb:latest # USE THIS IMAGE IF YOU ARE NOT RUNNING WINDOW FUNCTIONS
    image: mariadb:10.10.2
    container_name: mariadb
    environment:
      - PUID=<YOUR PUID>
      - PGID=<YOUR PGID>
      - MYSQL_ROOT_PASSWORD=<YOUR PASSWORD>
      - TZ=Europe/London
    volumes:
      # - ./.db:/config # USE THIS WITH COMMENTED OUT IMAGE
      - ./.db:/var/lib/mysql
    ports:
      - "5306:3306"
    restart: always

  baseball:
    build:
      context: .
      dockerfile: ./<YOUR DOCKER FILE>
    image: baseball
    environment:
      PORT: "8080"
    restart: on-failure
    volumes:
      - "./<A FILE>:/app/<A FILE>"
```

### Bashfile
Our bashfile is where everything is actually executed. Be sure to include the first line in your bashfile or it will not run! I would also recommend allowing the file to 'sleep' for a few seconds as this will ensure everything run smoothly. For example, if the docker-compose file runs a bit too fast it may hit the bashfile before the environment is ready. To print statements to the commandline use the 'echo' command. This is useful in seeing where your script currently is during run time.
```bash
#!/usr/bin/env bash

sleep 10
# Check if db exists
echo "Building database"
mysql -u <USER> -p<PASSWORD> -h mariadb -e "CREATE DATABASE <YOUR DATABASE>;"
echo "Dumping file..."
mysql -u <USER> -p<PASSWORD> -h mariadb <YOUR DATABASE> < <YOUR DUMPFILE>.sql

# Creating features
echo "Creating sql features..."
mysql -u <USER> -p<PASSWORD> -h mariadb <YOUR DATABASE> < <FEATURES>.sql

echo "Building model..."
python3 <PYTHON FILE>.py
```

# Issues and Bugs
Through out this project there where many issues. Some where overcome while other where dropped from the program entirely.

## Docker
This was probably what gave me the most issues. First I was receiving and error that my mariadbconnect was out-dated. Upgraded my version and the error persisted. To remedy this I ran the wget command you see in the Dockerfile. 

Next, I was having issues with my mariadb image I was using in the docker-compose file. It turns out that the 'lscr.io/linuxserver/mariadb:latest' does not support the latest version of mariadb and so when using window function would break. The cavoite here is that it would only break when running in a python script, not the SQL script that makes all the tables. To fix this issue I used a different image, the one directly from mariadb. With this, I no longer used the PUID and PGID which locked me out of deleting the baseball database running in the virtual environment.

The last issue I was having with docker is that I believed it was not executing my python file. I spent several days and multiple office hour sessions. It eventually came to the conclusion that Stack Overflow was not helping and Prof. Julien did not know why it was not running. I first decided to ensure my docker could run a python file. For this I created the classic 'HelloWorld.py'. This was a successful test as the container ran. I then had the idea of reducing the total number of predictors in test_env.py and test_env.sql. The idea behind this was local environment run time. I noticed that when I had less than 28 predictors I could run test_env.py in under a minute. My pre-final model had 35 predictors and would take 7 minutest to run locally. With 35 predictors I had docker run for over 3 hours and it never finished. With 28 predictors it takes docker roughly 15 minutes to run. Due to this the final model has 28 predictors and less overall predictive power than the model with 35 predictors.

## Bugs
### Sorting - Brute Force
Unfortunately, there is bug in the code that mismatches the predictors with brute force plots in the brute force table. This occurs when sorting the table in descending order based on the Weighted Difference of Mean Response. I tried using the reset_index function as well as the inPlace=True parameter. Neither helped. I also tried copying the dataframe over to another with the idea that any indexing would be zeroed out. Unfortunately this did not solve the issue either. My last idea was to sort the dataframe earlier then making the brute force plots off the re-sorted dataframe. Again, this did not work.

### Formatting - All Tables
For some reason when applying clickable links the CSS formatting is overwritten as well as removes table cells. CSS formatting was optional and having clickable links to graphs was not so it was an obvious choice here, function over style.

### Number of Predictors/Broken Predictors
Due to run time constraints, the total number of predictors had to be reduced. Sadly by reducing predictors the overall model became less predictive, but at least it runs in a reasonable amount of time. I also wanted to implement a Stolen v. Caught ratio for base stealing. This feature was a failure in the there where too many 0's (caught stealing) that it always averaged out to 0 on the 20 game rolling average. Another semi-broken feature was 100 day rolling averages. I could get it to run for a single game, but when doing multiple I let it run overnight and still it did not finish.

### Pre-Commit Hook (Safety)
When pushing my final code, I got an error saying my version of SQLAlchemy was a vulnerability and by upgrading to version X.X.X it would fix the vulnerability issue. I made the change, pushed my code and ran it again. Low and behold the code no longer worked. I added an ignore flag to my pre-commit hook to use the older version of SQLAlchemy and the issue was resolved. 

## Cheating
Originally I was unintentionally cheating in my models. I had a bunch of predictors that would 'give away' the results. After speaking with Julien, I understood that by creating a rolling variable the model would no longer cheat.

# Key Takeaways and What's Next
This project tested me in many ways. Previously, I had little to no experience programming in python as well as what machine learning was. Aside from the obvious that there was a large learning curve, what I learned from my model is that the modeling method does not matter nearly as much as the predictors present. When I had 35 predictors in my model I was pulling roughly 55% accuracy with the decision tree.

Next, I would like to test a few ideas I've had as well as implement new features. One idea I had would be to take Julien's decision tree and linear model and run them against the sklearn models I used. Another thing I would like to implement would be pruning to from the decision tree variable importance. I would also like to eventually implement a feature of rolling team wins. This feature would take the rolling 20 game sum of wins.