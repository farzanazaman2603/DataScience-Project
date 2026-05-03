library(readr)
set.seed(123)

full_data <- read_csv("Reviews.csv")

full_data <- full_data[!is.na(full_data$Text) & full_data$Text != "", ]
full_data$Text <- iconv(full_data$Text, from = "UTF-8", to = "ASCII", sub = "")
full_data <- na.omit(full_data)

sample_data <- full_data[sample(nrow(full_data), 200000), ]
write_csv(sample_data, "ids_final_dataset_sample_group_08.csv")

cat("Rows sampled:", nrow(sample_data), "\n")
cat("NA in Text:", sum(is.na(sample_data$Text)), "\n")

library(tm)
library(SnowballC)
corpus <- VCorpus(VectorSource(sample_data$Text))
corpus <- tm_map(corpus, content_transformer(tolower))
corpus <- tm_map(corpus, removePunctuation)
corpus <- tm_map(corpus, removeNumbers)
corpus <- tm_map(corpus, removeWords, stopwords("en"))
corpus <- tm_map(corpus, stripWhitespace)
corpus <- tm_map(corpus, stemDocument)
content(corpus[[1]])

for (i in 1:3) {
  cat(paste0("Review ", i, " (cleaned):\n"))
  cat(content(corpus[[i]]), "\n-------------------------\n")
}

dtm <- DocumentTermMatrix(corpus,
                          control = list(weighting = weightTfIdf))

dtm <- removeSparseTerms(dtm, 0.995)
dtm_matrix <- as.matrix(dtm)
cat("DTM dims:", paste(dim(dtm_matrix), collapse = " x "), "\n")
pca_result <- prcomp(dtm_matrix, center = TRUE, scale. = TRUE)
pca_data <- pca_result$x
cat("PCA dims:", paste(dim(pca_data), collapse = " x "), "\n")
set.seed(123)
k <- 3  # adjust if needed
km <- kmeans(pca_data, centers = k, nstart = 10, iter.max = 100)

sample_data$KMeans_Cluster <- as.factor(km$cluster)
cat("KMeans cluster counts:\n")
print(table(sample_data$KMeans_Cluster))
set.seed(123)
h_n <- 20000
sample_indices <- sample(nrow(pca_data), h_n)
small_sample <- pca_data[sample_indices, , drop = FALSE]
dist_matrix <- dist(small_sample)  
hc <- hclust(dist_matrix, method = "ward.D2")
hc_clusters <- cutree(hc, k = k)
sample_data$Hierarchical_Cluster <- NA
sample_data$Hierarchical_Cluster[sample_indices] <- as.factor(hc_clusters)
cat("Hierarchical sample cluster counts:\n")
print(table(sample_data$Hierarchical_Cluster, useNA = "ifany"))
library(dbscan)
set.seed(123)
db <- dbscan(pca_data[, 1:50], eps = 2.5, minPts = 5)
sample_data$DBSCAN_Cluster <- as.factor(db$cluster)
table(sample_data$DBSCAN_Cluster, useNA = "ifany")
library(dplyr)
sample_data$Final_Cluster <- case_when(
  sample_data$DBSCAN_Cluster != "0" ~ as.character(sample_data$DBSCAN_Cluster),
  !is.na(sample_data$Hierarchical_Cluster) ~ as.character(sample_data$Hierarchical_Cluster), 
  TRUE ~ as.character(sample_data$KMeans_Cluster) 
)

sample_data$Final_Cluster <- as.factor(sample_data$Final_Cluster)
table(sample_data$Final_Cluster)
library(dplyr)
dtm_df <- as.data.frame(dtm_matrix)
dtm_df$Cluster <- sample_data$KMeans_Cluster
dtm_df <- dtm_df[!is.na(dtm_df$Cluster), ]
term_sums <- dtm_df %>%
  group_by(Cluster) %>%
  summarise(across(where(is.numeric), sum), .groups = "drop")
top_terms <- term_sums %>%
  rowwise() %>%
  mutate(TopWords = paste(
    colnames(term_sums)[order(-c_across(where(is.numeric)))[1:5] + 1],
    collapse = ", "
  )) %>%
  ungroup() %>%
  select(Cluster, TopWords)

print(top_terms)
head(colnames(dtm_matrix), 10)
table(sample_data$KMeans_Cluster, useNA = "ifany")

library(dplyr)

dtm_df <- as.data.frame(dtm_matrix)
dtm_df$Cluster <- sample_data$Hierarchical_Cluster
dtm_df <- dtm_df[!is.na(dtm_df$Cluster), ]
term_sums <- dtm_df %>%
  group_by(Cluster) %>%
  summarise(across(where(is.numeric), sum), .groups = "drop")
top_terms <- term_sums %>%
  rowwise() %>%
  mutate(TopWords = paste(
    colnames(term_sums)[order(-c_across(where(is.numeric)))[1:5] + 1],
    collapse = ", "
  )) %>%
  ungroup() %>%
  select(Cluster, TopWords)
print(top_terms)
dtm_df <- as.data.frame(dtm_matrix)
dtm_df$Cluster <- sample_data$DBSCAN_Cluster
dtm_df <- dtm_df[!is.na(dtm_df$Cluster), ]
term_sums <- dtm_df %>%
  group_by(Cluster) %>%
  summarise(across(where(is.numeric), sum), .groups = "drop")
top_terms <- term_sums %>%
  rowwise() %>%
  mutate(TopWords = paste(
    colnames(term_sums)[order(-c_across(where(is.numeric)))[1:5] + 1],
    collapse = ", "
  )) %>%
  ungroup() %>%
  select(Cluster, TopWords)
print(top_terms)
readr::write_csv(sample_data, "ids_final_dataset_sample_group_08.csv")

library(ggplot2)
pca2 <- as.data.frame(pca_data[, 1:2])
colnames(pca2) <- c("PC1","PC2")
pca2$Cluster <- sample_data$KMeans_Cluster

ggplot(pca2, aes(PC1, PC2, color = Cluster)) +
  geom_point(alpha = 0.4, size = 0.7) +
  theme_minimal() +
  labs(title = "PCA (PC1–PC2) colored by KMeans clusters")
h_idx <- which(!is.na(sample_data$Hierarchical_Cluster))
pca_h <- as.data.frame(pca_data[h_idx, 1:2])
colnames(pca_h) <- c("PC1","PC2")
pca_h$Cluster <- sample_data$Hierarchical_Cluster[h_idx]
ggplot(pca_h, aes(PC1, PC2, color = Cluster)) +
  geom_point(alpha = 0.5, size = 0.7) +
  theme_minimal() +
  labs(title = "PCA (PC1–PC2) colored by Hierarchical clusters (20k sample)")

library(dbscan)
set.seed(123)
idx <- sample(nrow(pca_data), 10000)
kNNdistplot(pca_data[idx, 1:50], k = 5)
abline(h = 2.5, col = "red")
pca2_db <- as.data.frame(pca_data[, 1:2])
colnames(pca2_db) <- c("PC1","PC2")
pca2_db$Cluster <- sample_data$DBSCAN_Cluster
ggplot(pca2_db, aes(PC1, PC2, color = Cluster)) +
  geom_point(alpha = 0.4, size = 0.7) +
  theme_minimal() +
  labs(title = "PCA (PC1–PC2) colored by DBSCAN clusters")

readr::write_csv(sample_data, "ids_final_dataset_sample_group_08.csv")
library(tm)
sample_data$Cleaned_Text <- sapply(corpus, function(x) x$content)
head(sample_data$Cleaned_Text, 3)
readr::write_csv(sample_data, "ids_final_dataset_sample_group_08.csv")

save.image("final_workspace.RData")
load("final_workspace.RData")
