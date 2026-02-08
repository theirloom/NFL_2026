library(rpart)
library(rpart.plot)
library(dplyr)

# --- Load your data (replace with your actual data loading code) ---
# season_data <- read.csv("your_data.csv")  # Example: Replace with your data file

# --- PHI Plays ---
phi_plays <- season_data %>%
  filter(home_team == "PHI" | away_team == "PHI") %>%
  mutate(victory = ifelse(posteam_score > defteam_score, 1, 0))

# Calculate mean EPA values for PHI (for imputation)
mean_phi_pass_epa_home <- mean(phi_plays$total_home_pass_epa, na.rm = TRUE)
mean_phi_pass_epa_away <- mean(phi_plays$total_away_pass_epa, na.rm = TRUE)
mean_phi_rush_epa_home <- mean(phi_plays$total_home_rush_epa, na.rm = TRUE)
mean_phi_rush_epa_away <- mean(phi_plays$total_away_rush_epa, na.rm = TRUE)


phi_model_data <- phi_plays %>%
  select(victory, score_differential, game_seconds_remaining, wp, def_wp,
         total_home_pass_epa, total_away_pass_epa, total_home_rush_epa, total_away_rush_epa, sack, interception) %>%
  na.omit()

phi_tree_model <- rpart(victory ~., data = phi_model_data, method = "class", control = rpart.control(cp = 0.01))

print(summary(phi_tree_model))
rpart.plot(phi_tree_model, 
           main = "Decision Tree for PHI Wins",
           extra = 104, type = 4, fallen.leaves = TRUE, cex = 0.6, 
           branch.lty = 3, shadow.col = "gray", box.palette = "Greens")

# --- KC Plays ---
kc_plays <- season_data %>%
  filter(home_team == "KC" | away_team == "KC") %>%
  mutate(victory = ifelse(posteam_score > defteam_score, 1, 0))

# Calculate mean EPA values for KC (for imputation)
mean_kc_pass_epa_home <- mean(kc_plays$total_home_pass_epa, na.rm = TRUE)
mean_kc_pass_epa_away <- mean(kc_plays$total_away_pass_epa, na.rm = TRUE)
mean_kc_rush_epa_home <- mean(kc_plays$total_home_rush_epa, na.rm = TRUE)
mean_kc_rush_epa_away <- mean(kc_plays$total_away_rush_epa, na.rm = TRUE)


kc_model_data <- kc_plays %>%
  select(victory, score_differential, game_seconds_remaining, wp, def_wp,
         total_home_pass_epa, total_away_pass_epa, total_home_rush_epa, total_away_rush_epa, sack, interception) %>%
  na.omit()

kc_tree_model <- rpart(victory ~., data = kc_model_data, method = "class", control = rpart.control(cp = 0.01))

print(summary(kc_tree_model))
rpart.plot(kc_tree_model, 
           main = "Decision Tree for KC Wins",
           extra = 104, type = 4, fallen.leaves = TRUE, cex = 0.6, 
           branch.lty = 3, shadow.col = "gray", box.palette = "Blues")


# --- Head-to-Head Prediction ---
super_bowl_data <- data.frame(
  score_differential = 0,
  game_seconds_remaining = 3600,
  wp = 0.5,
  def_wp = 0.5,
  sack = 0,
  interception = 0
)

# Impute EPA values (using the means calculated earlier)
super_bowl_data$total_home_pass_epa <- mean_kc_pass_epa_home # Using KC's mean for "home" team
super_bowl_data$total_away_pass_epa <- mean_phi_pass_epa_away # Using PHI's mean for "away" team
super_bowl_data$total_home_rush_epa <- mean_kc_rush_epa_home
super_bowl_data$total_away_rush_epa <- mean_phi_rush_epa_away


kc_prediction <- predict(kc_tree_model, newdata = super_bowl_data, type = "prob")
print("KC Prediction:")
print(kc_prediction)

phi_prediction <- predict(phi_tree_model, newdata = super_bowl_data, type = "prob")
print("PHI Prediction:")
print(phi_prediction)

# Compare predictions
if (!is.null(kc_prediction) &&!is.null(phi_prediction) && nrow(kc_prediction) > 0 && nrow(phi_prediction) > 0) {
  if (kc_prediction > phi_prediction) {
    print("Based on these (likely flawed) models, KC is slightly favored.")
  } else if (kc_prediction < phi_prediction) {
    print("Based on these (likely flawed) models, PHI is slightly favored.")
  } else {
    print("Models are inconclusive.")
  }
} else {
  print("One or both models failed to produce predictions.")
}


library(dplyr)
library(glm2) # For glm2, which handles separation better

# --- Load your data (replace with your actual data loading code) ---
# season_data <- read.csv("your_data.csv")  # Example: Replace with your data file

# --- Prepare data for logistic regression ---

# Create a game-level dataset. We'll use the *last* play of each game to represent the game's outcome.
game_data <- season_data %>%
  group_by(game_id) %>%
  slice_tail(n = 1) %>% # Take the last play of each game
  ungroup() %>%
  mutate(kc_win = ifelse(home_team == "KC" & home_score > away_score | away_team == "KC" & away_score > home_score, 1, 0), # KC win (1) or loss (0)
         phi_win = ifelse(home_team == "PHI" & home_score > away_score | away_team == "PHI" & away_score > home_score, 1, 0)) %>% # PHI win (1) or loss (0)
  select(game_id, kc_win, phi_win, home_score, away_score, total_home_rush_epa, total_away_rush_epa, total_home_pass_epa, total_away_pass_epa,  # Include relevant features
         total_home_comp_air_epa, total_away_comp_air_epa, total_home_comp_yac_epa, total_away_comp_yac_epa,
         home_wp_post, away_wp_post, spread_line, total_line, temp, wind, roof, surface) %>%
  na.omit()  # Remove rows with missing values


# --- Train the Logistic Regression Model (KC) ---
#... (other code)

# --- Train the Logistic Regression Model (KC) ---
kc_model <- glm2(kc_win ~ total_home_rush_epa + total_away_rush_epa + total_home_pass_epa + 
                   total_away_pass_epa + total_home_comp_air_epa + total_away_comp_air_epa + 
                   total_home_comp_yac_epa + total_away_comp_yac_epa + home_wp_post + away_wp_post + 
                   spread_line + total_line + temp + wind + surface, # Removed roof
                 data = game_data, family = binomial())

print(summary(kc_model))

# --- Train the Logistic Regression Model (PHI) ---
phi_model <- glm2(phi_win ~ total_home_rush_epa + total_away_rush_epa + total_home_pass_epa + 
                    total_away_pass_epa + total_home_comp_air_epa + total_away_comp_air_epa + 
                    total_home_comp_yac_epa + total_away_comp_yac_epa + home_wp_post + away_wp_post + 
                    spread_line + total_line + temp + wind + surface, # Removed roof
                  data = game_data, family = binomial())

print(summary(phi_model))

# --- Prepare Super Bowl Data ---
super_bowl_data <- data.frame(
  total_home_rush_epa = mean(game_data$total_home_rush_epa, na.rm = TRUE),
  total_away_rush_epa = mean(game_data$total_away_rush_epa, na.rm = TRUE),
  total_home_pass_epa = mean(game_data$total_home_pass_epa, na.rm = TRUE),
  total_away_pass_epa = mean(game_data$total_away_pass_epa, na.rm = TRUE),
  total_home_comp_air_epa = mean(game_data$total_home_comp_air_epa, na.rm = TRUE),
  total_away_comp_air_epa = mean(game_data$total_away_comp_air_epa, na.rm = TRUE),
  total_home_comp_yac_epa = mean(game_data$total_home_comp_yac_epa, na.rm = TRUE),
  total_away_comp_yac_epa = mean(game_data$total_away_comp_yac_epa, na.rm = TRUE),
  home_wp_post = 0.5,
  away_wp_post = 0.5,
  spread_line = 0,
  total_line = 50,
  temp = 70,
  wind = 10,
  surface = "grass" # Or whatever the Super Bowl surface is
)

# Convert surface to factors (important for the model)
super_bowl_data$surface <- factor(super_bowl_data$surface, levels = unique(game_data$surface))


# --- Make Predictions ---
kc_prob <- predict(kc_model, newdata = super_bowl_data, type = "response")
phi_prob <- predict(phi_model, newdata = super_bowl_data, type = "response")

print(paste("Probability of KC winning:", kc_prob))
print(paste("Probability of PHI winning:", phi_prob))


library(glmnet)

# Convert factors to numeric (glmnet needs numeric input)
game_data$surface <- as.numeric(factor(game_data$surface))

# Create model matrix (required for glmnet)
x <- model.matrix(kc_win ~ total_home_rush_epa + total_away_rush_epa + total_home_pass_epa + 
                    total_away_pass_epa + total_home_comp_air_epa + total_away_comp_air_epa + 
                    total_home_comp_yac_epa + total_away_comp_yac_epa + home_wp_post + away_wp_post + 
                    spread_line + total_line + temp + wind + surface, data = game_data)[, -1] # Remove intercept column
y <- game_data$kc_win

# Train glmnet model (Lasso regularization as an example)
kc_model_glmnet <- glmnet(x, y, family = "binomial", alpha = 1) # alpha=1 for Lasso

# Find best lambda (cross-validation)
cv_fit <- cv.glmnet(x, y, family = "binomial", alpha = 1)
best_lambda <- cv_fit$lambda.min

# Refit model with best lambda
kc_model_final <- glmnet(x, y, family = "binomial", alpha = 1, lambda = best_lambda)

# Prepare Super Bowl data (convert surface to numeric and create model matrix)
super_bowl_data$surface <- as.numeric(factor(super_bowl_data$surface, levels = unique(game_data$surface))) # Match levels
new_x <- model.matrix(~ total_home_rush_epa + total_away_rush_epa + total_home_pass_epa + 
                        total_away_pass_epa + total_home_comp_air_epa + total_away_comp_air_epa + 
                        total_home_comp_yac_epa + total_away_comp_yac_epa + home_wp_post + away_wp_post + 
                        spread_line + total_line + temp + wind + surface, data = super_bowl_data)[, -1]


# Make predictions
kc_prob <- predict(kc_model_final, s = best_lambda, newx = new_x, type = "response")

print(paste("Probability of KC winning:", kc_prob))


#Repeat the same steps for the PHI model.

library(dplyr)
library(tidyr)
library(purrr)

library(dplyr)
library(tidyr)
library(purrr)

compute_and_scale_correlations <- function(df, win_loss_var = "success", cols_to_factor = NULL) {
  
  # 1. Convert win_loss_var to binary
  df <- df %>%
    mutate(!!sym(win_loss_var):= as.numeric(!!sym(win_loss_var)))
  
  # 2. Convert specified columns to factors (with tryCatch)
  if (!is.null(cols_to_factor)) {
    df <- df %>%
      mutate(across(all_of(cols_to_factor), ~tryCatch(as.factor(.), error = function(e).))) # Try to convert, keep original if fails
  }
  
  # 3. Create dummy variables (handling single-level factors)
  df_dummy <- df %>%
    select(-{{win_loss_var}}) %>%
    {
      dummies <- tryCatch({ # Try to create dummies
        model.matrix(~. - 1, data =.) %>% as_tibble()
      }, error = function(e) { # If error (e.g., single-level factor), return NULL
        warning(paste("Dummy variable creation failed:", e$message)) # Warn but continue
        return(NULL)
      })
      
      if (is.null(dummies)) { # Handle dummy creation failure
        return(tibble(variable = character(), correlation_original = numeric(), correlation_scaled = numeric())) # Return empty table
      }
      
      bind_cols(df %>% select({{win_loss_var}}), dummies) #Bind win_loss back in
    } %>%
    bind_cols(df %>% select_if(is.numeric) %>% select(-{{win_loss_var}})) %>% #Bind original numerics
    select(-where(is.character) & -where(is.factor)) # Remove original character/factor columns
  
  # 4. Separate numeric variables
  numeric_vars <- df_dummy %>%
    select_if(is.numeric) %>%
    select(-{{ win_loss_var }})
  
  
  # 5. Compute correlations (with tryCatch for cor())
  correlations_original <- tryCatch({
    numeric_vars %>%
      map_dfc(~ cor(.x, df_dummy[[win_loss_var]], use = "complete.obs")) %>%
      pivot_longer(everything(), names_to = "variable", values_to = "correlation_original")
  }, error = function(e) {
    warning(paste("Correlation calculation failed:", e$message))
    return(tibble(variable = character(), correlation_original = numeric()))
  })
  
  # 6. Scale numeric variables
  df_scaled <- df_dummy %>%
    mutate(across(where(is.numeric) &!{{ win_loss_var }}, scale))
  
  numeric_vars_scaled <- df_scaled %>%
    select_if(is.numeric) %>%
    select(-{{ win_loss_var }})
  
  # 7. Compute correlations with scaled values (with tryCatch)
  correlations_scaled <- tryCatch({
    numeric_vars_scaled %>%
      map_dfc(~ cor(.x, df_scaled[[win_loss_var]], use = "complete.obs")) %>%
      pivot_longer(everything(), names_to = "variable", values_to = "correlation_scaled")
  }, error = function(e) {
    warning(paste("Scaled correlation calculation failed:", e$message))
    return(tibble(variable = character(), correlation_scaled = numeric()))
  })
  
  # 8. Combine and tidy the results
  correlation_table <- correlations_original %>%
    left_join(correlations_scaled, by = "variable") %>%
    mutate(variable = gsub("\\..*", "", variable))
  
  return(correlation_table)
}



# Example usage (same as before):
cols_to_convert <- c("home_team", "away_team", "stadium",  "surface", "roof", "weather", "home_coach", "away_coach", "game_stadium") # List of columns
correlation_results <- compute_and_scale_correlations(kc_plays, win_loss_var = "success", cols_to_factor = cols_to_convert)
print(correlation_results)
View(correlation_results)
#write.csv(correlation_results, "correlation_results.csv", row.names = FALSE)

library(dplyr)
library(tidyr)

# Define the positions
positions <- c("QB", "TE", "P", "FS", "FB", "WR", "RB", "CB", "T", "SS", "OLB", "DE", "MLB", "G", "ILB")

# Function to safely calculate the mean of a column, handling missing columns and NA values
safe_mean <- function(column, data) {
  if (column %in% colnames(data)) {
    return(mean(data[[column]], na.rm = TRUE))
  } else {
    return(NA)
  }
}

# Function to summarize stats for a given position
summarize_position_stats <- function(pos_data) {
  pos_data %>%
    group_by(recent_team, player_display_name, position) %>%  # Group by team, player, and position
    summarise(
      avg_fantasy_points = safe_mean("fantasy_points", pos_data),
      avg_passing_yards = safe_mean("passing_yards", pos_data),
      avg_passing_tds = safe_mean("passing_tds", pos_data),
      avg_interceptions = safe_mean("interceptions", pos_data),
      avg_completions = safe_mean("completions", pos_data),
      avg_attempts = safe_mean("attempts", pos_data),
      avg_rushing_yards = safe_mean("rushing_yards", pos_data),
      avg_receiving_yards = safe_mean("receiving_yards", pos_data),
      avg_receptions = safe_mean("receptions", pos_data),
      avg_sacks = safe_mean("sacks", pos_data),
      avg_sack_yards = safe_mean("sack_yards", pos_data),
      avg_targets = safe_mean("targets", pos_data),
      avg_tackles = safe_mean("tackles", pos_data),
      avg_pass_breakups = safe_mean("pass_breakups", pos_data),
      avg_fumbles = safe_mean("fumbles", pos_data),
      avg_punt_average = safe_mean("punt_average", pos_data),
      .groups = "drop"
    )
}

# Loop through each position and summarize stats
position_summaries <- lapply(positions, function(pos) {
  player_stats %>%
    filter(position == pos) %>%
    summarize_position_stats()
})

# Combine all position summaries into one data frame
final_summary <- bind_rows(position_summaries)

# Reshape the data into tidy format (long format)
tidy_summary <- final_summary %>%
  pivot_longer(cols = starts_with("avg_"),
               names_to = "metric",
               values_to = "stats") %>%
  rename(team = recent_team, player = player_display_name)

# Display the tidy dataframe
print(tidy_summary%>%arrange(metric))

library(dplyr)
library(tidyr)

# Define the positions
positions <- c("QB", "TE", "P", "FS", "FB", "WR", "RB", "CB", "T", "SS", "OLB", "DE", "MLB", "G", "ILB")

# Function to safely calculate the mean of a column, handling missing columns and NA values
safe_mean <- function(column, data) {
  if (column %in% colnames(data)) {
    return(mean(data[[column]], na.rm = TRUE))
  } else {
    return(NA)
  }
}

# Function to summarize stats for a given position (revised)
summarize_position_stats <- function(pos_data) {
  pos_data %>%
    group_by(player_display_name) %>%  # Group by player
    summarise(
      recent_team = first(recent_team),  # Take the first recent_team value
      position = first(position),  # Take the first position value
      avg_fantasy_points = safe_mean("fantasy_points", cur_data()),
      avg_passing_yards = safe_mean("passing_yards", cur_data()),
      avg_passing_tds = safe_mean("passing_tds", cur_data()),
      avg_interceptions = safe_mean("interceptions", cur_data()),
      avg_completions = safe_mean("completions", cur_data()),
      avg_attempts = safe_mean("attempts", cur_data()),
      avg_rushing_yards = safe_mean("rushing_yards", cur_data()),
      avg_receiving_yards = safe_mean("receiving_yards", cur_data()),
      avg_receptions = safe_mean("receptions", cur_data()),
      avg_sacks = safe_mean("sacks", cur_data()),
      avg_sack_yards = safe_mean("sack_yards", cur_data()),
      avg_targets = safe_mean("targets", cur_data()),
      avg_tackles = safe_mean("tackles", cur_data()),
      avg_pass_breakups = safe_mean("pass_breakups", cur_data()),
      avg_fumbles = safe_mean("fumbles", cur_data()),
      avg_punt_average = safe_mean("punt_average", cur_data()),
      .groups = "drop"
    )
}

# Loop through each position and summarize stats
position_summaries <- lapply(positions, function(pos) {
  player_stats %>%
    filter(position == pos) %>%
    summarize_position_stats()
})

# Combine all position summaries into one data frame
final_summary <- bind_rows(position_summaries)

# Reshape the data into tidy format (long format)
tidy_summary <- final_summary %>%
  pivot_longer(cols = starts_with("avg_"),
               names_to = "metric",
               values_to = "stats") %>%
  rename(team = recent_team, player = player_display_name)

# Display the tidy dataframe
print(tidy_summary)


library(dplyr)
library(tidyr)

# Define the positions
positions <- c("QB", "TE", "P", "FS", "FB", "WR", "RB", "CB", "T", "SS", "OLB", "DE", "MLB", "G", "ILB")

# Function to safely calculate the mean of a column, handling missing columns and NA values
safe_mean <- function(column, data) {
  if (column %in% colnames(data)) {
    return(mean(data[[column]], na.rm = TRUE))
  } else {
    return(NA)
  }
}

# Function to summarize stats for a given position (revised for team summaries)
summarize_position_stats <- function(pos_data) {
  pos_data %>%
    group_by(recent_team, position) %>%  # Group by team and position
    summarise(
      avg_fantasy_points = safe_mean("fantasy_points", cur_data()),
      avg_passing_yards = safe_mean("passing_yards", cur_data()),
      avg_passing_tds = safe_mean("passing_tds", cur_data()),
      avg_interceptions = safe_mean("interceptions", cur_data()),
      avg_completions = safe_mean("completions", cur_data()),
      avg_attempts = safe_mean("attempts", cur_data()),
      avg_rushing_yards = safe_mean("rushing_yards", cur_data()),
      avg_receiving_yards = safe_mean("receiving_yards", cur_data()),
      avg_receptions = safe_mean("receptions", cur_data()),
      avg_sacks = safe_mean("sacks", cur_data()),
      avg_sack_yards = safe_mean("sack_yards", cur_data()),
      avg_targets = safe_mean("targets", cur_data()),
      avg_tackles = safe_mean("tackles", cur_data()),
      avg_pass_breakups = safe_mean("pass_breakups", cur_data()),
      avg_fumbles = safe_mean("fumbles", cur_data()),
      avg_punt_average = safe_mean("punt_average", cur_data()),
      .groups = "drop"
    )
}

# Loop through each position and summarize stats
position_summaries <- lapply(positions, function(pos) {
  player_stats %>%
    filter(position == pos) %>%
    summarize_position_stats()
})

# Combine all position summaries into one data frame
final_summary <- bind_rows(position_summaries)

# Reshape the data into tidy format (long format)
tidy_summary_team <- final_summary %>%
  pivot_longer(cols = starts_with("avg_"),
               names_to = "metric",
               values_to = "stats") %>%
  rename(team = recent_team)

# Display the tidy dataframe
print(tidy_summary_team)


library(dplyr)
library(tidyr)

# Define the positions
positions <- c("QB", "TE", "P", "FS", "FB", "WR", "RB", "CB", "T", "SS", "OLB", "DE", "MLB", "G", "ILB")

# Function to safely calculate the mean of a column, handling missing columns and NA values
safe_mean <- function(column, data) {
  if (column %in% colnames(data)) {
    return(mean(data[[column]], na.rm = TRUE))
  } else {
    return(NA)
  }
}

# Function to summarize stats for a given position (revised for position summaries)
summarize_position_stats <- function(pos_data) {
  pos_data %>%
    group_by(position) %>%  # Group by position only
    summarise(
      avg_fantasy_points = safe_mean("fantasy_points", cur_data()),
      avg_passing_yards = safe_mean("passing_yards", cur_data()),
      avg_passing_tds = safe_mean("passing_tds", cur_data()),
      avg_interceptions = safe_mean("interceptions", cur_data()),
      avg_completions = safe_mean("completions", cur_data()),
      avg_attempts = safe_mean("attempts", cur_data()),
      avg_rushing_yards = safe_mean("rushing_yards", cur_data()),
      avg_receiving_yards = safe_mean("receiving_yards", cur_data()),
      avg_receptions = safe_mean("receptions", cur_data()),
      avg_sacks = safe_mean("sacks", cur_data()),
      avg_sack_yards = safe_mean("sack_yards", cur_data()),
      avg_targets = safe_mean("targets", cur_data()),
      avg_tackles = safe_mean("tackles", cur_data()),
      avg_pass_breakups = safe_mean("pass_breakups", cur_data()),
      avg_fumbles = safe_mean("fumbles", cur_data()),
      avg_punt_average = safe_mean("punt_average", cur_data()),
      .groups = "drop"
    )
}

# Loop through each position and summarize stats
position_summaries <- lapply(positions, function(pos) {
  player_stats %>%
    filter(position == pos) %>%
    summarize_position_stats()
})

# Combine all position summaries into one data frame
final_summary <- bind_rows(position_summaries)

# Reshape the data into tidy format (long format)
tidy_summary_position <- final_summary %>%
  pivot_longer(cols = starts_with("avg_"),
               names_to = "metric",
               values_to = "stats")

# Display the tidy dataframe
print(tidy_summary_position)


# Calculate player deviations from team and league averages
player_deviations <- tidy_summary %>%
  left_join(tidy_summary_team, by = c("team", "position", "metric"), suffix = c("_player", "_team")) %>%
  left_join(tidy_summary_position, by = c("position", "metric"), suffix = c("_team", "")) %>%filter(!is.na(stats_player))%>%
  mutate(
    team_deviation = stats_player - stats_team,
    league_deviation = stats_player - stats
  ) %>%  # Group by metric to scale within each metric
  mutate(
    scaled_league_delta = (stats_player - stats) / sd(stats, na.rm = TRUE)  # Calculate scaled delta
  ) %>%
  ungroup()%>%
  filter(team %in% c("KC", "PHI"))

# Print the player deviations
print(player_deviations)

# Function to create a player profile (corrected)
library(dplyr)
library(tidyr)
library(purrr)
library(stringr)

#... (your existing code to generate player_deviations, tidy_summary_team, and tidy_summary_position)...

# Function to create a player profile with error handling (corrected)
create_player_profile <- function(player_data) {
  tryCatch({
    player_name <- player_data$player
    player_position <- player_data$position
    
    # Define relevant metrics for each position (customized)
    relevant_metrics <- case_when(
      player_position == "QB" ~ c("avg_passing_yards", "avg_passing_tds", "avg_interceptions", "avg_rushing_yards", "avg_sacks", "avg_sack_yards"),
      player_position %in% c("WR", "TE") ~ c("avg_receiving_yards", "avg_receptions", "avg_targets", "avg_receiving_tds", "avg_receiving_fumbles"),
      player_position == "RB" ~ c("avg_rushing_yards", "avg_rushing_tds", "avg_receptions", "avg_receiving_yards", "avg_rushing_fumbles"),
      player_position %in% c("CB", "FS", "SS") ~ c("avg_tackles", "avg_interceptions", "avg_pass_breakups", "avg_fumbles"),
      player_position %in% c("DE", "DT", "OLB", "MLB", "ILB") ~ c("avg_tackles", "avg_sacks", "avg_sack_yards", "avg_fumbles"),
      player_position %in% c("P") ~ c("avg_punt_average", "avg_punt_yards"),  # Assuming you have avg_punt_yards
      player_position %in% c("K") ~ c("avg_field_goals_made", "avg_field_goals_attempted", "avg_extra_points_made"),  # Assuming you have these metrics
      TRUE ~ c("avg_fantasy_points")  # Default for other positions
    )
    
    # Filter relevant metrics and format for printing
    profile_data <- player_data %>%
      filter(metric %in% relevant_metrics) %>%
      mutate(
        metric = str_replace(metric, "avg_", ""),
        Comparison = paste0(round(stats_player, 2), " (Team: ", round(stats_team, 2), ", League: ", round(stats, 2), ")")
      ) %>%
      select(position, metric, Comparison)
    
    # Print the player profile (inside tryCatch)
    cat("Player Profile:", player_name, "\n")
    cat("------------------\n")
    print(profile_data, row.names = FALSE)
    cat("\n")
    
  }, error = function(e) {
    cat("Error creating profile for:", player_data$player, "\n")
    cat("Error message:", e$message, "\n")
  })
}



# Group by player and create profiles
player_deviations %>%
  group_by(player) %>%
  nest(keep = TRUE) %>%  # Add keep = TRUE to keep the player column
  mutate(profile = map(data, create_player_profile))

# Capture the output in a list
profile_outputs <- player_deviations %>%
  group_by(player) %>%
  nest() %>%
  mutate(profile = map(data, ~ capture.output(create_player_profile(.)))) %>%
  pull(profile)

# Print the captured output
print(profile_outputs)

# Group by player and create profiles (with explicit player column)
player_deviations %>%
  group_by(player) %>%
  nest() %>%
  mutate(profile = map(data, ~ create_player_profile(.x %>% mutate(player = player)))) %>%  # Add player column explicitly
  pull(profile)
