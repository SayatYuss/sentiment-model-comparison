# install.packages(c("tm", "SnowballC", "dplyr", "randomForest", "gmodels", 
#                    "pROC", "gbm", "caret", "adabag"))

# --- Основные (Данные и NLP) ---
library(tm)          # Для текстовой предобработки (Text Mining)
library(SnowballC)   # Для стемминга (алгоритм Snowball)
library(dplyr)       # Для манипуляций с данными

# --- Модели ---
library(randomForest) # Random Forest
library(gbm)          # Gradient Boosting Machine
library(adabag)       # AdaBoost

# --- Оценка моделей ---
library(caret)        # Для 'confusionMatrix' (используется GBM и AdaBoost)
library(gmodels)      # Для 'CrossTable' (используется RF)
library(pROC)         # Для ROC-кривых


################################################################################
# ==== 1. ЗАГРУЗКА И ПОДГОТОВКА ДАННЫХ ====
################################################################################

cat("[1.0] Загрузка данных 'reviews_balanced.csv'...\n")

# Загружаем данные, с проверкой кодировки (ваш tryCatch - хороший ход)
tryCatch({
  data <- read.csv("datasets/reviews_balanced_10k.csv", fileEncoding="UTF-8", stringsAsFactors = FALSE)
}, error = function(e) {
  cat("Ошибка при загрузке UTF-8, пробую cp1251...\n")
  data <<- read.csv("reviews_balanced_10k.csv", fileEncoding="cp1251", stringsAsFactors = FALSE)
})

# Заполняем пропуски в текстовых полях
data$pros[is.na(data$pros)] <- ""
data$cons[is.na(data$cons)] <- ""
data$text[is.na(data$text)] <- ""

# Создаем единое текстовое поле
data$full_text <- paste(data$pros, data$cons, data$text, sep = " ")

# Создаем целевую переменную (фактор)
data$sentiment <- factor(ifelse(data$rating >= 4, "positive", "negative"))

cat("[1.1] Распределение классов в полном датасете:\n")
print(table(data$sentiment))


################################################################################
# ==== 2. ПРЕДООБРАБОТКА ТЕКСТА (NLP) И DTM ====
################################################################################

cat("[2.0] Начало предобработки текста (NLP)...\n")

# Создаем корпус (Corpus)
corpus <- VCorpus(VectorSource(data$full_text))

# Создаем функцию-трансформер для стемминга
stem_russian <- content_transformer(function(x) {
  words <- unlist(strsplit(x, "\\s+"))
  words_stemmed <- wordStem(words, language = "russian")
  paste(words_stemmed, collapse = " ")
})

# Выполняем цепочку преобразований
corpus <- tm_map(corpus, content_transformer(tolower)) # в нижний регистр
corpus <- tm_map(corpus, removeNumbers)               # убрать цифры
corpus <- tm_map(corpus, removePunctuation)           # убрать пунктуацию
corpus <- tm_map(corpus, removeWords, stopwords("russian")) # убрать стоп-слова
corpus <- tm_map(corpus, stem_russian)                # стемминг
corpus <- tm_map(corpus, stripWhitespace)             # убрать лишние пробелы

cat("[2.1] Предобработка текста завершена.\n")

# --- Создание DTM ---
cat("[2.2] Создание DTM...\n")
dtm <- DocumentTermMatrix(corpus)
saveRDS(dtm, "dtms/dtm_10k.rds")
# dtm <- readRDS("dtm.rds")

# Уменьшаем разреженность.
# Убираем слова, которые появляются менее чем в 0.5% документов.
dtm_sparse <- removeSparseTerms(dtm, 0.995) 

# Преобразуем DTM в data.frame
dtm_df <- as.data.frame(as.matrix(dtm_sparse))
colnames(dtm_df) <- make.names(colnames(dtm_df)) # Делаем имена столбцов валидными

# Добавляем нашу целевую переменную
dtm_df$sentiment <- data$sentiment

saveRDS(dtm_df, "dtms/dtm_df_10k.rds")

cat("[2.3] Финальный data.frame 'dtm_df' готов.\n")


################################################################################
# ==== 3. РАЗДЕЛЕНИЕ НА TRAIN / TEST ВЫБОРКИ ====
################################################################################
cat("[3.0] Разделение на train (70%) и test (30%)...\n")

set.seed(123)
train_index <- sample(1:nrow(dtm_df), 0.7 * nrow(dtm_df))
train_data <- dtm_df[train_index, ]
test_data  <- dtm_df[-train_index, ]

cat("[3.1] Размеры выборок:\n")
cat("Train:", nrow(train_data), "строк\n")
cat("Test:", nrow(test_data), "строк\n")


################################################################################
# ==== 4. МОДЕЛЬ 1: RANDOM FOREST (RF) ====
################################################################################

cat("\n[4.0] Запуск обучения: МОДЕЛЬ 1 - RANDOM FOREST...\n")

# forest_wb <- readRDS("forest_model.rds")

forest_wb <- randomForest(
  formula = sentiment ~ .,
  data = train_data,
  ntree = 500,
  importance = TRUE
)

saveRDS(forest_wb, "models/ds10k/forest_model_10k.rds")

cat("[4.1] Обучение RF завершено.\n")
print(forest_wb)

# --- Оценка RF ---
cat("\n[4.2] Оценка RF на тестовой выборке:\n")
rf_predictions <- predict(forest_wb, test_data, type = "class")

cat("\n📊 Random Forest (Wildberries) confusion matrix:\n")
print(CrossTable(x = rf_predictions, y = test_data$sentiment, prop.chisq = FALSE))

rf_accuracy <- mean(rf_predictions == test_data$sentiment)
cat("\n✅ Accuracy Random Forest:", round(rf_accuracy, 3), "\n")

# --- ROC-кривая RF ---
rf_probs <- predict(forest_wb, test_data, type = "prob")[, "positive"]
rf_roc <- roc(test_data$sentiment, rf_probs, levels = c("negative", "positive"))

plot(rf_roc, col = "blue", lwd = 2, main = "ROC-кривая: Random Forest")
cat("AUC Random Forest:", auc(rf_roc), "\n")


################################################################################
# ==== 5. МОДЕЛЬ 2: GRADIENT BOOSTING (GBM) ====
################################################################################

cat("\n[5.0] Запуск обучения: МОДЕЛЬ 2 - GRADIENT BOOSTING (GBM)...\n")

# --- Подготовка данных для GBM ---
# gbm с 'bernoulli' требует числовой цели 0/1.
# Мы не меняем train_data, а создаем 'gbm_train'
gbm_train_data <- train_data
gbm_test_data  <- test_data

gbm_train_data$label <- ifelse(gbm_train_data$sentiment == "positive", 1, 0)
gbm_test_data$label  <- ifelse(gbm_test_data$sentiment == "positive", 1, 0)

# gbm_model <- readRDS("gbm_wildberries_model.rds")

# --- Обучение GBM ---
gbm_model <- gbm(
  formula = label ~ . - sentiment,  # Предсказываем 0/1, убираем фактор 'sentiment'
  distribution = "bernoulli",
  data = gbm_train_data,
  n.trees = 200,
  interaction.depth = 3,
  shrinkage = 0.05,
  n.minobsinnode = 10,
  cv.folds = 5,
  verbose = TRUE,
  n.cores = parallel::detectCores()
)

cat("[5.1] Обучение GBM завершено.\n")

# --- Сохранение GBM ---
model_file_name_gbm <- "models/ds10k/gbm_wildberries_model_10k.rds"
saveRDS(gbm_model, file = model_file_name_gbm)
cat(paste("✅ Модель GBM сохранена в файл:", model_file_name_gbm, "\n"))

# --- Оценка GBM ---
cat("\n[5.2] Оценка GBM на тестовой выборке:\n")
best_iter <- gbm.perf(gbm_model, method = "cv")
cat("Оптимальное число деревьев (по CV):", best_iter, "\n")

pred_probs_gbm <- predict(
  gbm_model, 
  newdata = gbm_test_data, 
  n.trees = best_iter, 
  type = "response"
)

# Превращаем вероятности в классы
pred_class_gbm <- ifelse(pred_probs_gbm > 0.5, "positive", "negative")

# Матрица ошибок (используем caret::confusionMatrix)
conf_mat_gbm <- confusionMatrix(
  data = as.factor(pred_class_gbm), 
  reference = gbm_test_data$sentiment, # Сравниваем с оригинальным 'sentiment'
  positive = "positive"
)

print(conf_mat_gbm)


################################################################################
# ==== 6. МОДЕЛЬ 3: ADABOOST (adabag) ====
################################################################################

cat("\n[6.0] Запуск обучения: МОДЕЛЬ 3 - ADABOOST...\n")

cat("[3.1] Размеры выборок:\n")
cat("Train:", nrow(train_data), "строк\n")
cat("Test:", nrow(test_data), "строк\n")

ada_model <- boosting(
  formula = sentiment ~ ., # <-- ИСКЛЮЧАЕМ 'label'
  data = train_data,
  boos = TRUE,
  mfinal = 50,
)

cat("[6.1] Обучение AdaBoost завершено.\n")

# --- Сохранение AdaBoost ---
model_file_name_ada <- "models/ds10k/adaboost_wildberries_model_10k.rds"
saveRDS(ada_model, file = model_file_name_ada)
cat(paste("✅ Модель AdaBoost сохранена в файл:", model_file_name_ada, "\n"))

# --- Оценка AdaBoost ---
cat("\n[6.2] Оценка AdaBoost на тестовой выборке:\n")
pred_ada <- predict.boosting(ada_model, newdata = test_data)
pred_class_ada <- pred_ada$class

# Матрица ошибок
conf_mat_ada <- confusionMatrix(
  data = as.factor(pred_class_ada), 
  reference = test_data$sentiment,
  positive = "positive"
)

print(conf_mat_ada)


################################################################################
# ==== 7. СРАВНЕНИЕ РЕЗУЛЬТАТОВ ====
################################################################################

cat("\n\n======== ФИНАЛЬНЫЕ РЕЗУЛЬТАТЫ ========\n")

cat("Модель 1: Random Forest\n")
cat("   - Accuracy:", rf_accuracy, "\n")
cat("   - AUC:", auc(rf_roc), "\n")
cat("   - Recall (positive):", conf_mat_gbm$byClass['Sensitivity'], "(для GBM)\n") # Пример
cat("   - Recall (negative):", conf_mat_gbm$byClass['Specificity'], "(для GBM)\n") # Пример

cat("\nМодель 2: Gradient Boosting (GBM)\n")
cat("   - Accuracy:", conf_mat_gbm$overall['Accuracy'], "\n")
cat("   - Recall (positive):", conf_mat_gbm$byClass['Sensitivity'], "\n")
cat("   - Recall (negative):", conf_mat_gbm$byClass['Specificity'], "\n")

cat("\nМодель 3: AdaBoost\n")
cat("   - Accuracy:", conf_mat_ada$overall['Accuracy'], "\n")
cat("   - Recall (positive):", conf_mat_ada$byClass['Sensitivity'], "\n")
cat("   - Recall (negative):", conf_mat_ada$byClass['Specificity'], "\n")

cat("\n========================================\n")
