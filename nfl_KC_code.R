# Load necessary libraries (if not already loaded)
library(dplyr)
library(ggplot2)
library(cluster)
library(factoextra)
library(nflfastR)


# Load necessary libraries (if not already loaded)
library(dplyr)
library(ggplot2)
library(cluster)
library(factoextra)
library(nflfastR)

# Prepare Player Data Function (from previous response - no changes needed)
prepare_player_data <- function(player_stats, player_name_for_analysis) {
  #' ... (prepare_player_data function code from previous response) ...
  player_data <- player_stats %>%
    filter(player_name == player_name_for_analysis)
  
  if(nrow(player_data) == 0) {
    stop(paste("No data found for player:", player_name_for_analysis))
    return(NULL) # Or handle no data found case as appropriate for your workflow
  }
  cat("Data for player '", player_name_for_analysis, "' selected. player_data dimensions:", dim(player_data), "\n") # DEBUG: Check player_data
  print(head(player_data)) # DEBUG: Show first few rows of player_data
  
  
  # 2. Select features for clustering.
  clustering_features <- c(
    "completions", "attempts", "passing_yards", "passing_tds", "interceptions",
    "rushing_yards", "rushing_tds", "fantasy_points_ppr"
  )
  cat("Clustering Features:", clustering_features, "\n") # DEBUG: Check clustering_features
  cat("Column names in player_data:", colnames(player_data), "\n") # DEBUG: Check column names in player_data
  
  
  # 3. Data Cleaning and Validation
  player_data_numeric <- player_data %>%
    select(all_of(clustering_features)) %>%
    mutate_all(as.numeric)
  
  cat("Class of player_data_numeric:", class(player_data_numeric), "\n") # DEBUG: Check class
  cat("player_data_numeric before NA removal dimensions:", dim(player_data_numeric), "\n") # DEBUG
  print(summary(player_data_numeric)) # DEBUG: Summary before NA removal
  cat("Are there NAs in player_data_numeric before NA removal?", any(is.na(player_data_numeric)), "\n") # DEBUG
  cat("Are there NaNs in player_data_numeric before NA removal?", any(is.nan(as.matrix(player_data_numeric))), "\n") # DEBUG: Check for NaNs
  cat("Are there Infs in player_data_numeric before NA removal?", any(is.infinite(as.matrix(player_data_numeric))), "\n") # DEBUG: Check for Infs
  
  # Explicitly check rushing_yards and rushing_tds for non-finite values BEFORE na.omit
  cat("Are there non-finite values in rushing_yards before na.omit?", any(!is.finite(player_data_numeric$rushing_yards)), "\n") # DEBUG
  cat("Are there non-finite values in rushing_tds before na.omit?", any(!is.finite(player_data_numeric$rushing_tds)), "\n") # DEBUG
  
  
  player_data_numeric <- na.omit(player_data_numeric) # Remove rows with NA in selected columns - consider imputation if needed
  cat("player_data_numeric after NA removal dimensions:", dim(player_data_numeric), "\n") # DEBUG: dimensions after NA removal
  cat("Are there NAs in player_data_numeric after NA removal?", any(is.na(player_data_numeric)), "\n") # DEBUG: Check for NAs after removal
  cat("Are there NaNs in player_data_numeric after NA removal?", any(is.nan(as.matrix(player_data_numeric))), "\n") # DEBUG: Check for NaNs after removal
  cat("Are there Infs in player_data_numeric after NA removal?", any(is.infinite(as.matrix(player_data_numeric))), "\n") # DEBUG: Check for Infs after removal
  # Explicitly check rushing_yards and rushing_tds for non-finite values AFTER na.omit
  cat("Are there non-finite values in rushing_yards after na.omit?", any(!is.finite(player_data_numeric$rushing_yards)), "\n") # DEBUG
  cat("Are there non-finite values in rushing_tds after na.omit?", any(!is.finite(player_data_numeric$rushing_tds)), "\n") # DEBUG
  
  
  # Check for constant columns (zero variance) BEFORE scaling
  constant_cols <- sapply(player_data_numeric, function(col) var(col, na.rm = TRUE) == 0)
  if(any(constant_cols)) {
    warning(paste("Warning: Removing constant columns before scaling:", paste(names(player_data_numeric)[constant_cols], collapse = ", ")))
    player_data_numeric <- player_data_numeric[, !constant_cols, drop = FALSE] # drop = FALSE ensures it's still a dataframe even if only one column remains
    if(ncol(player_data_numeric) == 0) {
      stop("No numeric features with variance left for clustering after removing constant columns and NAs.")
    }
  }
  
  
  # Check again if there are enough rows with complete, valid data for clustering
  if(nrow(player_data_numeric) < 2) {
    stop("Not enough complete data points for clustering after handling missing values and constant columns.")
  }
  
  
  return(player_data_numeric)
}


# Analyze Player Clusters Function (modified to return player_data)
analyze_player_clusters <- function(player_data_numeric, player_data, player_name_for_analysis) { # Added player_name_for_analysis
  #' Performs k-means clustering and analyzes the clusters for a given player's numeric data.
  #' Returns the player_data dataframe with cluster assignments.
  #'
  #' @param player_data_numeric Dataframe of numeric features for a single player.
  #' @param player_data       The original player data dataframe.
  #' @param player_name_for_analysis Player name (for informative messages)
  #'
  #' @return player_data Dataframe with added 'cluster' column, or NULL if clustering fails.
  
  if(is.null(player_data_numeric) || nrow(player_data_numeric) < 2) {
    warning("Insufficient data for clustering for player: ", player_name_for_analysis, ". Skipping analysis.") # Added player name to warning
    return(NULL) # Or handle insufficient data case as appropriate
  }
  
  # 4. Scale the data - very important for k-means.
  player_data_scaled <- scale(player_data_numeric)
  cat("Class of player_data_scaled after scaling:", class(player_data_scaled), "\n") # DEBUG: Check class of scaled data
  cat("str(player_data_scaled) after scaling:\n") # DEBUG: Structure of scaled data
  str(player_data_scaled)
  cat("Are there NAs in player_data_scaled after scaling?", any(is.na(player_data_scaled)), "\n") # DEBUG: Check NAs after scaling
  cat("Are there NaNs in player_data_scaled after scaling?", any(is.nan(player_data_scaled)), "\n") # DEBUG: Check NaNs after scaling
  cat("Are there Infs in player_data_scaled after scaling?", any(is.infinite(player_data_scaled)), "\n") # DEBUG: Check Infs after scaling
  cat("player_data_scaled dimensions:", dim(player_data_scaled), "\n") # DEBUG: dimensions after scaling
  print(head(player_data_scaled)) # DEBUG: Show scaled data head
  cat("Summary of player_data_scaled as vector after scaling:\n") # DEBUG: Summary as vector
  print(summary(as.vector(player_data_scaled)))
  
  
  # For demonstration, let's assume k=3 clusters based on a potential elbow plot or prior knowledge.
  k_value <- 3
  
  # 5. Perform K-means clustering.
  set.seed(123) # for reproducibility
  # Debugging fviz_nbclust directly
  cat("Running fviz_nbclust for optimal k...\n") # DEBUG
  fviz_nbclust_result <- tryCatch({
    fviz_nbclust(player_data_scaled, kmeans, method = "wss")
  }, error = function(e) {
    warning(paste("Warning: Error in fviz_nbclust (skipped):", e$message))
    return(NULL) # Return NULL if fviz_nbclust fails, continue with kmeans
  })
  print("fviz_nbclust output (if successful):") # DEBUG
  print(fviz_nbclust_result) # DEBUG
  
  cat("Running kmeans clustering...\n") # DEBUG
  kmeans_result <- tryCatch({
    kmeans(player_data_scaled, centers = k_value, nstart = 25)
  }, error = function(e) {
    stop(paste("Error in k-means clustering:", e$message))
  })
  
  
  # 8. Analyze and compare the clusters (only if clustering was successful).
  if(!is.null(kmeans_result)) { # Proceed only if kmeans_result is not NULL (clustering succeeded)
    
    # Add cluster assignments back to the original player data.
    player_data$cluster <- factor(kmeans_result$cluster)
    
    # a. Cluster Centroids - understand the characteristics of each cluster.
    cluster_centroids <- as.data.frame(kmeans_result$centers)
    colnames(cluster_centroids) <- colnames(player_data_scaled) # Use column names from scaled data
    print("Cluster Centroids (Scaled Features):")
    print(cluster_centroids)
    
    # To understand the centroids in original scale (more interpretable):
    # We need to unscale the centroids.
    unscaled_centroids <- scale(cluster_centroids, center = -attr(player_data_scaled, "scaled:center"), scale = 1/attr(player_data_scaled, "scaled:scale"))
    print("Cluster Centroids (Original Scale):")
    colnames(unscaled_centroids) <- colnames(player_data_scaled) # Keep column names consistent
    print(as.data.frame(unscaled_centroids))
    
    
    # b. Visualize clusters (if possible in 2D - here we'll use PCA for visualization if > 2 features)
    if(ncol(player_data_scaled) >= 2) {
      pca_result <- tryCatch({
        prcomp(player_data_scaled)
      }, error = function(e) {
        warning(paste("Warning: PCA failed for visualization:", e$message))
        return(NULL) # Return NULL if PCA fails, so plotting is skipped
      })
      
      if(!is.null(pca_result)) { # Only plot if PCA was successful
        player_data$PC1 <- pca_result$x[,1]
        player_data$PC2 <- pca_result$x[,2]
        
        print(ggplot(player_data, aes(x = PC1, y = PC2, color = cluster)) +
                geom_point() +
                ggtitle(paste("K-means Clustering of Player:", player_name_for_analysis)) +
                labs(color = "Cluster"))
      }
    } else {
      print("Clustering visualization is not possible with less than 2 features after cleaning.")
    }
    
    
    # c. Comparative analysis based on original features and circumstances.
    # Boxplots to compare distributions of original features across clusters.
    for(feature in colnames(player_data_numeric)) { # Iterate over *valid* feature names
      print(ggplot(player_data, aes(x = cluster, y = !!sym(feature), fill = cluster)) +
              geom_boxplot() +
              ggtitle(paste("Distribution of", feature, "across Clusters for Player:", player_name_for_analysis)) +
              labs(fill = "Cluster") +
              theme_minimal())
    }
    
    # Analyze based on 'circumstances' like 'opponent_team' and 'season_type'.
    # Example: Opponent team distribution in each cluster.
    print("Opponent Team Distribution across Clusters:")
    print(player_data %>% group_by(cluster, opponent_team) %>% summarise(n = n()) %>% print(n=30))
    
    print("Season Type Distribution across Clusters:")
    print(player_data %>% group_by(cluster, season_type) %>% summarise(n = n()))
    
    print("Week Distribution across Clusters:")
    print(player_data %>% group_by(cluster, week) %>% summarise(n = n()))
    
    cat("\nAnalysis completed for player:", player_name_for_analysis, "\n")
    cat("Check the printed outputs for cluster centroids, visualizations, and feature distributions.\n")
    cat("Remember to run the elbow method (fviz_nbclust) to determine the optimal number of clusters for a more rigorous analysis.\n")
    
    return(player_data) # Explicitly return player_data with cluster assignments
  } else {
    warning("K-means clustering failed for player:", player_name_for_analysis, ". Comparative analysis skipped.") # Added player name to warning
    return(NULL) # Return NULL if clustering failed
  }
}


# --- Main script to run functions over all KC players and store results ---

# 1. Data Loading
current_season <- 2024
player_stats <- load_player_stats(seasons = current_season)

# 2. Get list of KC players
kc_players <- player_stats %>%
  filter(recent_team == "KC") %>%
  select(player_display_name, player_name) %>% # Select player_name as well
  unique()

print("List of KC Players to analyze:")
print(kc_players)

# 3. Initialize an empty list to store results
all_players_cluster_data <- list()

# 4. Loop through each KC player
for (i in 1:nrow(kc_players)) {
  player_name_for_analysis <- kc_players$player_name[i] # Use player_name
  player_display_name <- kc_players$player_display_name[i] # For printing
  
  cat("\n--- Analyzing player: ", player_display_name, " ---\n")
  
  # Prepare player data
  player_data_numeric <- tryCatch({
    prepare_player_data(player_stats, player_name_for_analysis)
  }, error = function(e) {
    warning(paste("Warning: Data preparation failed for player", player_display_name, ":", e$message))
    return(NULL) # Return NULL if data prep fails, continue to next player
  })
  
  # Analyze clusters if data preparation was successful
  if (!is.null(player_data_numeric)) {
    player_data_with_clusters <- tryCatch({
      analyze_player_clusters(player_data_numeric, player_data = player_stats %>% filter(player_name == player_name_for_analysis), player_name_for_analysis = player_name_for_analysis) # Pass player_name for warnings
    }, error = function(e) {
      warning(paste("Warning: Cluster analysis failed for player", player_display_name, ":", e$message))
      return(NULL) # Return NULL if cluster analysis fails, continue to next player
    })
    
    if (!is.null(player_data_with_clusters)) {
      cat("Clustering and analysis completed successfully for player: ", player_display_name, "\n")
      # Store the result in the list, using player_display_name as name for easier access later
      all_players_cluster_data[[player_display_name]] <- player_data_with_clusters
    }
  }
  cat("--- Completed analysis for player: ", player_display_name, " ---\n")
}

cat("\n--- Analysis completed for all KC players ---\n")

# 5. Accessing the stored data
print("\n--- Summary of Stored Data ---")
print(paste("Analysis dataframes stored for players:", names(all_players_cluster_data)))

# Example: Access the cluster data for Travis Kelce
if ("Travis Kelce" %in% names(all_players_cluster_data)) {
  travis_kelce_data <- all_players_cluster_data[["Travis Kelce"]]
  print(head(travis_kelce_data)) # Print the first few rows of Travis Kelce's data with cluster assignments
  # You can now perform further analysis or visualization on travis_kelce_data
}
# Prepare Player Data Function (from previous response - no changes needed)
prepare_player_data <- function(player_stats, player_name_for_analysis) {
  #' ... (prepare_player_data function code from previous response) ...
  player_data <- player_stats %>%
    filter(player_name == player_name_for_analysis)
  
  if(nrow(player_data) == 0) {
    stop(paste("No data found for player:", player_name_for_analysis))
    return(NULL) # Or handle no data found case as appropriate for your workflow
  }
  cat("Data for player '", player_name_for_analysis, "' selected. player_data dimensions:", dim(player_data), "\n") # DEBUG: Check player_data
  print(head(player_data)) # DEBUG: Show first few rows of player_data
  
  
  # 2. Select features for clustering.
  clustering_features <- c(
    "completions", "attempts", "passing_yards", "passing_tds", "interceptions",
    "rushing_yards", "rushing_tds", "fantasy_points_ppr"
  )
  cat("Clustering Features:", clustering_features, "\n") # DEBUG: Check clustering_features
  cat("Column names in player_data:", colnames(player_data), "\n") # DEBUG: Check column names in player_data
  
  
  # 3. Data Cleaning and Validation
  player_data_numeric <- player_data %>%
    select(all_of(clustering_features)) %>%
    mutate_all(as.numeric)
  
  cat("Class of player_data_numeric:", class(player_data_numeric), "\n") # DEBUG: Check class
  cat("player_data_numeric before NA removal dimensions:", dim(player_data_numeric), "\n") # DEBUG
  print(summary(player_data_numeric)) # DEBUG: Summary before NA removal
  cat("Are there NAs in player_data_numeric before NA removal?", any(is.na(player_data_numeric)), "\n") # DEBUG
  cat("Are there NaNs in player_data_numeric before NA removal?", any(is.nan(as.matrix(player_data_numeric))), "\n") # DEBUG: Check for NaNs
  cat("Are there Infs in player_data_numeric before NA removal?", any(is.infinite(as.matrix(player_data_numeric))), "\n") # DEBUG: Check for Infs
  
  # Explicitly check rushing_yards and rushing_tds for non-finite values BEFORE na.omit
  cat("Are there non-finite values in rushing_yards before na.omit?", any(!is.finite(player_data_numeric$rushing_yards)), "\n") # DEBUG
  cat("Are there non-finite values in rushing_tds before na.omit?", any(!is.finite(player_data_numeric$rushing_tds)), "\n") # DEBUG
  
  
  player_data_numeric <- na.omit(player_data_numeric) # Remove rows with NA in selected columns - consider imputation if needed
  cat("player_data_numeric after NA removal dimensions:", dim(player_data_numeric), "\n") # DEBUG: dimensions after NA removal
  cat("Are there NAs in player_data_numeric after NA removal?", any(is.na(player_data_numeric)), "\n") # DEBUG: Check for NAs after removal
  cat("Are there NaNs in player_data_numeric after NA removal?", any(is.nan(as.matrix(player_data_numeric))), "\n") # DEBUG: Check for NaNs after removal
  cat("Are there Infs in player_data_numeric after NA removal?", any(is.infinite(as.matrix(player_data_numeric))), "\n") # DEBUG: Check for Infs after removal
  # Explicitly check rushing_yards and rushing_tds for non-finite values AFTER na.omit
  cat("Are there non-finite values in rushing_yards after na.omit?", any(!is.finite(player_data_numeric$rushing_yards)), "\n") # DEBUG
  cat("Are there non-finite values in rushing_tds after na.omit?", any(!is.finite(player_data_numeric$rushing_tds)), "\n") # DEBUG
  
  
  # Check for constant columns (zero variance) BEFORE scaling
  constant_cols <- sapply(player_data_numeric, function(col) var(col, na.rm = TRUE) == 0)
  if(any(constant_cols)) {
    warning(paste("Warning: Removing constant columns before scaling:", paste(names(player_data_numeric)[constant_cols], collapse = ", ")))
    player_data_numeric <- player_data_numeric[, !constant_cols, drop = FALSE] # drop = FALSE ensures it's still a dataframe even if only one column remains
    if(ncol(player_data_numeric) == 0) {
      stop("No numeric features with variance left for clustering after removing constant columns and NAs.")
    }
  }
  
  
  # Check again if there are enough rows with complete, valid data for clustering
  if(nrow(player_data_numeric) < 2) {
    stop("Not enough complete data points for clustering after handling missing values and constant columns.")
  }
  
  
  return(player_data_numeric)
}


# Analyze Player Clusters Function (modified to return player_data)
analyze_player_clusters <- function(player_data_numeric, player_data, player_name_for_analysis) { # Added player_name_for_analysis
  #' Performs k-means clustering and analyzes the clusters for a given player's numeric data.
  #' Returns the player_data dataframe with cluster assignments.
  #'
  #' @param player_data_numeric Dataframe of numeric features for a single player.
  #' @param player_data       The original player data dataframe.
  #' @param player_name_for_analysis Player name (for informative messages)
  #'
  #' @return player_data Dataframe with added 'cluster' column, or NULL if clustering fails.
  
  if(is.null(player_data_numeric) || nrow(player_data_numeric) < 2) {
    warning("Insufficient data for clustering for player: ", player_name_for_analysis, ". Skipping analysis.") # Added player name to warning
    return(NULL) # Or handle insufficient data case as appropriate
  }
  
  # 4. Scale the data - very important for k-means.
  player_data_scaled <- scale(player_data_numeric)
  cat("Class of player_data_scaled after scaling:", class(player_data_scaled), "\n") # DEBUG: Check class of scaled data
  cat("str(player_data_scaled) after scaling:\n") # DEBUG: Structure of scaled data
  str(player_data_scaled)
  cat("Are there NAs in player_data_scaled after scaling?", any(is.na(player_data_scaled)), "\n") # DEBUG: Check NAs after scaling
  cat("Are there NaNs in player_data_scaled after scaling?", any(is.nan(player_data_scaled)), "\n") # DEBUG: Check NaNs after scaling
  cat("Are there Infs in player_data_scaled after scaling?", any(is.infinite(player_data_scaled)), "\n") # DEBUG: Check Infs after scaling
  cat("player_data_scaled dimensions:", dim(player_data_scaled), "\n") # DEBUG: dimensions after scaling
  print(head(player_data_scaled)) # DEBUG: Show scaled data head
  cat("Summary of player_data_scaled as vector after scaling:\n") # DEBUG: Summary as vector
  print(summary(as.vector(player_data_scaled)))
  
  
  # For demonstration, let's assume k=3 clusters based on a potential elbow plot or prior knowledge.
  k_value <- 3
  
  # 5. Perform K-means clustering.
  set.seed(123) # for reproducibility
  # Debugging fviz_nbclust directly
  cat("Running fviz_nbclust for optimal k...\n") # DEBUG
  fviz_nbclust_result <- tryCatch({
    fviz_nbclust(player_data_scaled, kmeans, method = "wss")
  }, error = function(e) {
    warning(paste("Warning: Error in fviz_nbclust (skipped):", e$message))
    return(NULL) # Return NULL if fviz_nbclust fails, continue with kmeans
  })
  print("fviz_nbclust output (if successful):") # DEBUG
  print(fviz_nbclust_result) # DEBUG
  
  cat("Running kmeans clustering...\n") # DEBUG
  kmeans_result <- tryCatch({
    kmeans(player_data_scaled, centers = k_value, nstart = 25)
  }, error = function(e) {
    stop(paste("Error in k-means clustering:", e$message))
  })
  
  
  # 8. Analyze and compare the clusters (only if clustering was successful).
  if(!is.null(kmeans_result)) { # Proceed only if kmeans_result is not NULL (clustering succeeded)
    
    # Add cluster assignments back to the original player data.
    player_data$cluster <- factor(kmeans_result$cluster)
    
    # a. Cluster Centroids - understand the characteristics of each cluster.
    cluster_centroids <- as.data.frame(kmeans_result$centers)
    colnames(cluster_centroids) <- colnames(player_data_scaled) # Use column names from scaled data
    print("Cluster Centroids (Scaled Features):")
    print(cluster_centroids)
    
    # To understand the centroids in original scale (more interpretable):
    # We need to unscale the centroids.
    unscaled_centroids <- scale(cluster_centroids, center = -attr(player_data_scaled, "scaled:center"), scale = 1/attr(player_data_scaled, "scaled:scale"))
    print("Cluster Centroids (Original Scale):")
    colnames(unscaled_centroids) <- colnames(player_data_scaled) # Keep column names consistent
    print(as.data.frame(unscaled_centroids))
    
    
    # b. Visualize clusters (if possible in 2D - here we'll use PCA for visualization if > 2 features)
    if(ncol(player_data_scaled) >= 2) {
      pca_result <- tryCatch({
        prcomp(player_data_scaled)
      }, error = function(e) {
        warning(paste("Warning: PCA failed for visualization:", e$message))
        return(NULL) # Return NULL if PCA fails, so plotting is skipped
      })
      
      if(!is.null(pca_result)) { # Only plot if PCA was successful
        player_data$PC1 <- pca_result$x[,1]
        player_data$PC2 <- pca_result$x[,2]
        
        print(ggplot(player_data, aes(x = PC1, y = PC2, color = cluster)) +
                geom_point() +
                ggtitle(paste("K-means Clustering of Player:", player_name_for_analysis)) +
                labs(color = "Cluster"))
      }
    } else {
      print("Clustering visualization is not possible with less than 2 features after cleaning.")
    }
    
    
    # c. Comparative analysis based on original features and circumstances.
    # Boxplots to compare distributions of original features across clusters.
    for(feature in colnames(player_data_numeric)) { # Iterate over *valid* feature names
      print(ggplot(player_data, aes(x = cluster, y = !!sym(feature), fill = cluster)) +
              geom_boxplot() +
              ggtitle(paste("Distribution of", feature, "across Clusters for Player:", player_name_for_analysis)) +
              labs(fill = "Cluster") +
              theme_minimal())
    }
    
    # Analyze based on 'circumstances' like 'opponent_team' and 'season_type'.
    # Example: Opponent team distribution in each cluster.
    print("Opponent Team Distribution across Clusters:")
    print(player_data %>% group_by(cluster, opponent_team) %>% summarise(n = n()) %>% print(n=30))
    
    print("Season Type Distribution across Clusters:")
    print(player_data %>% group_by(cluster, season_type) %>% summarise(n = n()))
    
    print("Week Distribution across Clusters:")
    print(player_data %>% group_by(cluster, week) %>% summarise(n = n()))
    
    cat("\nAnalysis completed for player:", player_name_for_analysis, "\n")
    cat("Check the printed outputs for cluster centroids, visualizations, and feature distributions.\n")
    cat("Remember to run the elbow method (fviz_nbclust) to determine the optimal number of clusters for a more rigorous analysis.\n")
    
    return(player_data) # Explicitly return player_data with cluster assignments
  } else {
    warning("K-means clustering failed for player:", player_name_for_analysis, ". Comparative analysis skipped.") # Added player name to warning
    return(NULL) # Return NULL if clustering failed
  }
}


# --- Main script to run functions over all KC players and store results ---

# 1. Data Loading
current_season <- 2024
player_stats <- load_player_stats(seasons = current_season)

# 2. Get list of KC players
kc_players <- player_stats %>%
  filter(recent_team == "KC") %>%
  select(player_display_name, player_name) %>% # Select player_name as well
  unique()

print("List of KC Players to analyze:")
print(kc_players)

# 3. Initialize an empty list to store results
all_players_cluster_data <- list()

# 4. Loop through each KC player
for (i in 1:nrow(kc_players)) {
  player_name_for_analysis <- kc_players$player_name[i] # Use player_name
  player_display_name <- kc_players$player_display_name[i] # For printing
  
  cat("\n--- Analyzing player: ", player_display_name, " ---\n")
  
  # Prepare player data
  player_data_numeric <- tryCatch({
    prepare_player_data(player_stats, player_name_for_analysis)
  }, error = function(e) {
    warning(paste("Warning: Data preparation failed for player", player_display_name, ":", e$message))
    return(NULL) # Return NULL if data prep fails, continue to next player
  })
  
  # Analyze clusters if data preparation was successful
  if (!is.null(player_data_numeric)) {
    player_data_with_clusters <- tryCatch({
      analyze_player_clusters(player_data_numeric, player_data = player_stats %>% filter(player_name == player_name_for_analysis), player_name_for_analysis = player_name_for_analysis) # Pass player_name for warnings
    }, error = function(e) {
      warning(paste("Warning: Cluster analysis failed for player", player_display_name, ":", e$message))
      return(NULL) # Return NULL if cluster analysis fails, continue to next player
    })
    
    if (!is.null(player_data_with_clusters)) {
      cat("Clustering and analysis completed successfully for player: ", player_display_name, "\n")
      # Store the result in the list, using player_display_name as name for easier access later
      all_players_cluster_data[[player_display_name]] <- player_data_with_clusters
    }
  }
  cat("--- Completed analysis for player: ", player_display_name, " ---\n")
}

cat("\n--- Analysis completed for all KC players ---\n")

# 5. Accessing the stored data
print("\n--- Summary of Stored Data ---")
print(paste("Analysis dataframes stored for players:", names(all_players_cluster_data)))

# Example: Access the cluster data for Travis Kelce
if ("Travis Kelce" %in% names(all_players_cluster_data)) {
  travis_kelce_data <- all_players_cluster_data[["Travis Kelce"]]
  print(head(travis_kelce_data)) # Print the first few rows of Travis Kelce's data with cluster assignments
  # You can now perform further analysis or visualization on travis_kelce_data
}

library(stringr)
library(dplyr)
library(forcats)

filter_plays_by_player <- function(season_data, kc_players) {
  player_names_regex <- paste(kc_players$player_name, collapse = "|")
  player_names_regex <- str_replace_all(player_names_regex, "[[:punct:]]", "\\\\.")
  
  filtered_data <- season_data %>%
    filter(str_detect(desc, player_names_regex)) %>%
    mutate(matched_player = stringr::str_extract(desc, player_names_regex)) %>%
    # Classify time in seconds into bins (adjust bin size as needed)
    mutate(time_bin_numeric = cut(game_seconds_remaining, breaks = seq(0, max(game_seconds_remaining, na.rm = TRUE) + 60, by = 60),  # 1-minute bins
                                  labels = FALSE, right = FALSE)) %>% # Right = FALSE makes the intervals closed on the left and open on the right.
    # Create time bin labels dynamically
    mutate(time_bin = case_when(
      !is.na(time_bin_numeric) ~ paste0((time_bin_numeric - 1), "-", time_bin_numeric, " min"),
      TRUE ~ NA_character_ # Keep NA values as NA
    )) %>%
    mutate(time_bin = as_factor(time_bin)) %>% # Convert to factor *after* creating labels
    # Classify down into factors
    mutate(down_fct = as_factor(down)) # Convert 'down' to a factor
  
  return(filtered_data)
}

# Example usage:
filtered_plays <- filter_plays_by_player(season_data, kc_players)

# Now you can summarize by player, time bin, and down:
summary_data <- filtered_plays %>%
  group_by(matched_player, time_bin, down_fct) %>%
  summarize(n_plays = n(),.groups = "drop") # Count plays in each group

print(summary_data)

# Or get more detailed stats:
detailed_summary <- filtered_plays %>%
  group_by(matched_player, time_bin, down_fct) %>%
  summarize(n_plays = n(),
            avg_yards = mean(yards_gained, na.rm = TRUE), # Example statistic
            .groups = "drop")

print(detailed_summary)


library(stringr)
library(dplyr)
library(forcats)

filter_plays_by_player <- function(season_data, kc_players) {
  player_names_regex <- paste(kc_players$player_name, collapse = "|")
  player_names_regex <- str_replace_all(player_names_regex, "[[:punct:]]", "\\\\.")
  
  filtered_data <- season_data %>%
    filter(str_detect(desc, player_names_regex)) %>%
    mutate(matched_player = stringr::str_extract(desc, player_names_regex)) %>%
    # Classify time in seconds into bins (adjust bin size as needed)
    mutate(time_bin_numeric = cut(game_seconds_remaining, breaks = seq(0, max(game_seconds_remaining, na.rm = TRUE) + 60, by = 60),  # 1-minute bins
                                  labels = FALSE, right = FALSE)) %>% # Right = FALSE makes the intervals closed on the left and open on the right.
    # Create time bin labels dynamically
    mutate(time_bin = case_when(
      !is.na(time_bin_numeric) ~ paste0((time_bin_numeric - 1), "-", time_bin_numeric, " min"),
      TRUE ~ NA_character_ # Keep NA values as NA
    )) %>%
    mutate(time_bin = as_factor(time_bin)) %>% # Convert to factor *after* creating labels
    # Classify down into factors
    mutate(down_fct = as_factor(down)) %>% # Convert 'down' to a factor
    # Add beginning/middle/end classification
    mutate(game_period = case_when(
      quarter_seconds_remaining > 15 * 60 ~ "Beginning",  # First 15 minutes of the quarter
      quarter_seconds_remaining <= 15 * 60 & quarter_seconds_remaining > 5 * 60 ~ "Middle", # Next 10 minutes
      quarter_seconds_remaining <= 5 * 60 & quarter_seconds_remaining >=0 ~ "End",      # Last 5 minutes
      TRUE ~ NA_character_
    )) %>%
    mutate(game_period = as_factor(game_period))%>%
    # Add Offense/Defense classification
    mutate(team_type = ifelse(defteam == "KC", "Offense", "Defense")) %>%
    mutate(team_type = as_factor(team_type))  # Convert to factor
  
  
  return(filtered_data)
}

# Example usage:
filtered_plays <- filter_plays_by_player(season_data, kc_players)

# Now you can summarize by player, time bin, down, and game_period:
summary_data <- filtered_plays %>%
  group_by(matched_player, time_bin, down_fct, game_period) %>%
  summarize(n_plays = n(),.groups = "drop") # Count plays in each group

print(summary_data)

# Or get more detailed stats:
detailed_summary <- filtered_plays %>%
  group_by(team_type,time_bin, down_fct, game_period) %>%
  summarize(n_plays = n(),
            avg_yards = mean(yards_gained, na.rm = TRUE), # Example statistic
            .groups = "drop")

print(detailed_summary)

# Load necessary libraries
library(rpart)
library(dplyr)

# Filter for KC plays
kc_plays <- season_data %>% 
  filter(home_team == "KC" | away_team == "KC") %>% 
  mutate(victory = ifelse(posteam_score > defteam_score, 1, 0)) # 1 if KC wins, 0 otherwise
library(rpart)
library(rpart.plot)

# Assuming your data is in a data frame called 'season_data'

# Filter for KC plays and create the 'victory' column (as you've already done)
kc_plays <- season_data %>%
  filter(home_team == "KC" | away_team == "KC") %>%
  mutate(victory = ifelse(posteam_score > defteam_score, 1, 0))

# Prepare the data for the model (as you've already done)
model_data <- kc_plays %>%
  select(victory, score_differential, game_seconds_remaining, play_type, yards_gained, wp, def_wp,
         total_home_pass_epa, total_away_pass_epa, total_home_rush_epa, total_away_rush_epa, sack, interception) %>% # Corrected 'sacks' to 'sack'
  na.omit()

# Create the decision tree model.  Using 'victory' as the outcome.
tree_model <- rpart(victory ~ ., data = model_data, method = "class", control = rpart.control(cp = 0.01)) # cp controls complexity

# Print a summary of the tree
print(summary(tree_model))

# Plot the decision tree
rpart.plot(tree_model, 
           main = "Decision Tree for KC Wins",
           extra = 104, # Display probabilities and percentages
           type = 4,      # Different tree style
           fallen.leaves = TRUE, # Leaves at the bottom
           cex = 0.6,     # Adjust text size
           branch.lty = 3,  # Dashed branches
           shadow.col = "gray", # Shadow for the boxes
           box.palette = "Blues") # Color scheme

#To predict on new data (e.g., a Super Bowl scenario)

#Example new data (replace with actual values for the Super Bowl)
new_data <- data.frame(
  score_differential = 0, # Example: game starts at 0-0
  game_seconds_remaining = 3600, # Example: start of game
  play_type = "pass", # Example (you might not know this in advance!)
  yards_gained = 10, # Example
  wp = 0.5, # Example
  def_wp = 0.5, # Example
  total_home_pass_epa = 0, # Example
  total_away_pass_epa = 0, # Example
  total_home_rush_epa = 0, # Example
  total_away_rush_epa = 0, # Example
  sack = 0, # Example
  interception = 0 # Example
)

# Make predictions
predictions <- predict(tree_model, newdata = new_data, type = "class")

# Print the predictions
print(predictions)

#To get probabilities
probabilities <- predict(tree_model, newdata = new_data, type = "prob")
print(probabilities)


# --- PHI Plays ---
phi_plays <- season_data %>%
  filter(home_team == "PHI" | away_team == "PHI") %>%
  mutate(victory = ifelse(posteam_score > defteam_score, 1, 0))

phi_model_data <- phi_plays %>%
  select(victory, score_differential, game_seconds_remaining, play_type, yards_gained, wp, def_wp,
         total_home_pass_epa, total_away_pass_epa, total_home_rush_epa, total_away_rush_epa, sack, interception) %>%
  na.omit()

phi_tree_model <- rpart(victory ~ ., data = phi_model_data, method = "class", control = rpart.control(cp = 0.01))

print(summary(phi_tree_model))
rpart.plot(phi_tree_model, 
           main = "Decision Tree for PHI Wins",
           extra = 104, type = 4, fallen.leaves = TRUE, cex = 0.6, 
           branch.lty = 3, shadow.col = "gray", box.palette = "Greens") # Different color for PHI



# --- Head-to-Head Prediction (Example) ---

# This is where you'll need to define the "new_data" for the Super Bowl.
# These values should represent the *current* state or expected conditions
# for the Super Bowl, not past game data.  This is the biggest challenge
# because many of these values will be unknown!

super_bowl_data <- data.frame(
  score_differential = 0,  # Start of game, presumably
  game_seconds_remaining = 3600, # Start of game
  play_type = "NA", # Not applicable for game prediction.  Remove from model if needed.
  yards_gained = NA, # Not applicable for game prediction. Remove from model if needed.
  wp = 0.5,  # Starting win probability
  def_wp = 0.5, # Starting defensive win probability
  total_home_pass_epa = NA, # Not readily available for a future game
  total_away_pass_epa = NA,  # Not readily available for a future game
  total_home_rush_epa = NA, # Not readily available for a future game
  total_away_rush_epa = NA,  # Not readily available for a future game
  sack = 0, # Likely 0 at the start of the game
  interception = 0 # Likely 0 at the start of the game
)

# Remove play-specific variables for game prediction
super_bowl_data$play_type <- NULL
super_bowl_data$yards_gained <- NULL


# Make predictions for KC
kc_prediction <- predict(kc_tree_model, newdata = super_bowl_data, type = "prob")
print("KC Prediction:")
print(kc_prediction)

# Make predictions for PHI
phi_prediction <- predict(phi_tree_model, newdata = super_bowl_data, type = "prob")
print("PHI Prediction:")
print(phi_prediction)

# Compare predictions (simple example)
if (kc_prediction[1, 2] > phi_prediction[1, 2]) {  # Comparing probabilities of winning (column 2)
  print("Based on these (likely flawed) models, KC is slightly favored.")
} else if (kc_prediction[1, 2] < phi_prediction[1, 2]) {
  print("Based on these (likely flawed) models, PHI is slightly favored.")
} else {
  print("Models are inconclusive.")
}

pass<-season_data%>%select(posteam,defteam,yardline_100,yards_gained,yards_after_catch,play_type,pass,pass_length,pass_attempt,pass_location)


pass_length_location <- pass %>%
  filter(pass_attempt == 1) %>%
  group_by(yardline_100, pass_length, pass_location) %>%
  summarize(n = n(), .groups = "drop") %>%
  group_by(yardline_100) %>%
  mutate(proportion = n / sum(n)) %>% # Calculate proportions
  ungroup()
library(dplyr)
library(ggplot2)

# 1. Pass Success Rate by Yardline
pass_success <- pass %>%
  filter(pass_attempt == 1) %>%
  group_by(yardline_100) %>%
  summarize(
    attempts = n(),
    completions = sum(ifelse(yards_gained > 0, 1, 0), na.rm = TRUE),
    completion_rate = completions / attempts,
    .groups = "drop"
  )

plot1 <- ggplot(pass_success, aes(x = yardline_100, y = completion_rate)) +
  geom_line() +
  geom_smooth(method = "loess", se = FALSE) +
  labs(title = "Pass Completion Rate vs. Yardline", x = "Yardline", y = "Completion Rate") +
  scale_x_reverse() +
  theme_bw()

ggsave("pass_completion_rate.png", plot1, width = 10, height = 6, units = "in", dpi = 300)  # Example dimensions and DPI


# 2. Yards Gained Distribution by Yardline
pass_yards <- pass %>%
  filter(pass_attempt == 1) %>%
  mutate(yardline_group = cut(yardline_100, breaks = seq(0, 100, by = 10), labels = FALSE)) %>%
  group_by(yardline_group) %>%
  mutate(avg_yards = mean(yards_gained, na.rm=TRUE)) %>%
  ungroup()

plot2 <- ggplot(pass_yards, aes(x = factor(yardline_group), y = yards_gained)) +
  geom_boxplot() +
  geom_point(aes(y = avg_yards), color = "red", shape = 16, size = 3) +
  labs(title = "Yards Gained Distribution by Yardline Group", x = "Yardline Group (10-yard increments)", y = "Yards Gained") +
  scale_x_discrete(labels = paste0((0:9)*10, "-", (1:10)*10)) +
  theme_bw()

ggsave("yards_gained_distribution.png", plot2, width = 10, height = 6, units = "in", dpi = 300)


# 3. Pass Length and Location vs. Yardline
pass_length_location <- pass %>%
  filter(pass_attempt == 1) %>%
  group_by(yardline_100, pass_length, pass_location) %>%
  summarize(n = n(), .groups = "drop") %>%
  group_by(yardline_100) %>%
  mutate(proportion = n / sum(n)) %>%
  ungroup()

plot3 <- ggplot(pass_length_location, aes(x = yardline_100, y = proportion, fill = interaction(pass_length, pass_location))) +
  geom_area() +
  labs(title = "Pass Length and Location vs. Yardline", x = "Yardline", y = "Proportion", fill = "Pass Type") +
  scale_x_reverse() +
  theme_bw()

ggsave("pass_length_location.png", plot3, width = 12, height = 8, units = "in", dpi = 300) # Slightly larger for this chart


library(dplyr)
library(ggplot2)

# 1. Pass Success Rate by Yardline, facet by posteam
pass_success <- pass %>%
  filter(pass_attempt == 1) %>%
  group_by(posteam, yardline_100) %>%
  summarize(
    attempts = n(),
    completions = sum(ifelse(yards_gained > 0, 1, 0), na.rm = TRUE),
    completion_rate = completions / attempts,
  .groups = "drop"
  )

plot1 <- ggplot(pass_success, aes(x = yardline_100, y = completion_rate)) +
  geom_line() +
  geom_smooth(method = "loess", se = FALSE) +
  labs(title = "Pass Completion Rate vs. Yardline", x = "Yardline", y = "Completion Rate") +
  scale_x_reverse() +
  theme_bw() +
  facet_wrap(~ posteam)  # Facet by posteam

ggsave("pass_completion_rate_by_team.png", plot1, width = 12, height = 8, units = "in", dpi = 300)


# 2. Yards Gained Distribution by Yardline, facet by posteam
pass_yards <- pass %>%
  filter(pass_attempt == 1) %>%
  mutate(yardline_group = cut(yardline_100, breaks = seq(0, 100, by = 10), labels = FALSE)) %>%
  group_by(posteam, yardline_group) %>%
  mutate(avg_yards = mean(yards_gained, na.rm=TRUE)) %>%
  ungroup()

plot2 <- ggplot(pass_yards, aes(x = factor(yardline_group), y = yards_gained)) +
  geom_boxplot() +
  geom_point(aes(y = avg_yards), color = "red", shape = 16, size = 3) +
  labs(title = "Yards Gained Distribution by Yardline Group", x = "Yardline Group (10-yard increments)", y = "Yards Gained") +
  scale_x_discrete(labels = paste0((0:9)*10, "-", (1:10)*10)) +
  theme_bw() +
  facet_wrap(~ posteam)  # Facet by posteam

ggsave("yards_gained_distribution_by_team.png", plot2, width = 12, height = 8, units = "in", dpi = 300)


# 3. Pass Length and Location vs. Yardline, facet by posteam
pass_length_location <- pass %>%
  filter(pass_attempt == 1) %>%
  group_by(posteam, yardline_100, pass_length, pass_location) %>%
  summarize(n = n(),.groups = "drop") %>%
  group_by(posteam, yardline_100) %>%
  mutate(proportion = n / sum(n)) %>%
  ungroup()

plot3 <- ggplot(pass_length_location, aes(x = yardline_100, y = proportion, fill = interaction(pass_length, pass_location))) +
  geom_area() +
  labs(title = "Pass Length and Location vs. Yardline", x = "Yardline", y = "Proportion", fill = "Pass Type") +
  scale_x_reverse() +
  theme_bw() +
  facet_wrap(~ posteam)  # Facet by posteam

ggsave("pass_length_location_by_team.png", plot3, width = 14, height = 10, units = "in", dpi = 300)


library(dplyr)
library(dplyr)

# Define the positions
positions <- c("QB", "TE", "P", "FS", "FB", "WR", "RB", "CB", "T", "SS", "OLB", "DE", "MLB", "G", "ILB")

# Initialize an empty list to store comparisons
comparisons <- list()

# Loop through each position and compare stats for KC and PHI players
for (pos in positions) {
  
  # Filter players for the specific position
  pos_data <- player_stats %>%
    filter(position == pos, recent_team %in% c("KC", "PHI"))
  
  # Summarize stats for KC players
  kc_stats <- pos_data %>%
    filter(recent_team == "KC") %>%
    summarise(
      avg_fantasy_points = mean(fantasy_points, na.rm = TRUE),
      avg_passing_yards = mean(passing_yards, na.rm = TRUE),
      avg_passing_tds = mean(passing_tds, na.rm = TRUE),
      avg_interceptions = mean(interceptions, na.rm = TRUE),
      avg_completions = mean(completions, na.rm = TRUE),
      avg_attempts = mean(attempts, na.rm = TRUE),
      avg_rushing_yards = mean(rushing_yards, na.rm = TRUE),
      avg_receiving_yards = mean(receiving_yards, na.rm = TRUE),
      avg_receptions = mean(receptions, na.rm = TRUE),
      avg_sacks = mean(sacks, na.rm = TRUE),
      avg_sack_yards = mean(sack_yards, na.rm = TRUE),
      avg_targets = mean(targets, na.rm = TRUE),
      avg_tackles = mean(tackles, na.rm = TRUE),
      avg_pass_breakups = mean(pass_breakups, na.rm = TRUE),
      avg_fumbles = mean(fumbles, na.rm = TRUE)
    )
  
  # Include punt_average for punters (P) if the column exists
  if ("punt_average" %in% colnames(pos_data)) {
    kc_stats <- kc_stats %>%
      mutate(avg_punt_average = mean(punt_average, na.rm = TRUE))
  } else {
    kc_stats <- kc_stats %>%
      mutate(avg_punt_average = NA)
  }
  
  # Summarize stats for PHI players
  phi_stats <- pos_data %>%
    filter(recent_team == "PHI") %>%
    summarise(
      avg_fantasy_points = mean(fantasy_points, na.rm = TRUE),
      avg_passing_yards = mean(passing_yards, na.rm = TRUE),
      avg_passing_tds = mean(passing_tds, na.rm = TRUE),
      avg_interceptions = mean(interceptions, na.rm = TRUE),
      avg_completions = mean(completions, na.rm = TRUE),
      avg_attempts = mean(attempts, na.rm = TRUE),
      avg_rushing_yards = mean(rushing_yards, na.rm = TRUE),
      avg_receiving_yards = mean(receiving_yards, na.rm = TRUE),
      avg_receptions = mean(receptions, na.rm = TRUE),
      avg_sacks = mean(sacks, na.rm = TRUE),
      avg_sack_yards = mean(sack_yards, na.rm = TRUE),
      avg_targets = mean(targets, na.rm = TRUE),
      avg_tackles = mean(tackles, na.rm = TRUE),
      avg_pass_breakups = mean(pass_breakups, na.rm = TRUE),
      avg_fumbles = mean(fumbles, na.rm = TRUE)
    )
  
  # Include punt_average for punters (P) if the column exists
  if ("punt_average" %in% colnames(pos_data)) {
    phi_stats <- phi_stats %>%
      mutate(avg_punt_average = mean(punt_average, na.rm = TRUE))
  } else {
    phi_stats <- phi_stats %>%
      mutate(avg_punt_average = NA)
  }
  
  # Combine the stats into a data frame
  comparison <- bind_cols(kc_stats, phi_stats) %>%
    mutate(position = pos)
  
  # Add to the comparisons list
  comparisons[[pos]] <- comparison
}

# Combine all the position comparisons into a single data frame
final_comparison <- bind_rows(comparisons)

# View the final comparison data frame
print(final_comparison)
