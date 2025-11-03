# --- 0. ЗАГРУЗКА БИБЛИОТЕК ---
# Библиотеки для моделей и их оценки
library(randomForest) # Для RF
library(gbm)          # Для GBM
library(adabag)       # Для AdaBoost
library(caret)        # Для confusionMatrix (GBM, AdaBoost)
library(gmodels)      # Для CrossTable (RF)
library(pROC)         # Для ROC-кривых и AUC

cat("[0.0] Все библиотеки загружены.\n")

# --- 1. ОПРЕДЕЛЕНИЕ ПУТЕЙ ---
# Путь к предобработанному датасету (DTM в виде data.frame)
dtm_df_path <- "dtms/dtm_df_10k.rds"

# Пути к сохраненным моделям
model_path_rf  <- "models/ds10k/forest_model_10k.rds"
model_path_gbm <- "models/ds10k/gbm_wildberries_model_10k.rds"
model_path_ada <- "models/ds10k/adaboost_wildberries_model_10k.rds"

cat("[1.0] Пути к файлам определены.\n")


# --- 2. ЗАГРУЗКА ДАННЫХ И ВОССОЗДАНИЕ ВЫБОРОК ---
cat(paste("[2.0] Загрузка предобработанных данных из:", dtm_df_path, "\n"))

if (!file.exists(dtm_df_path)) {
  stop(paste("!!! ОШИБКА: Файл dtm_df не найден по пути:", dtm_df_path))
}
dtm_df <- readRDS(dtm_df_path)

cat("[2.1] Данные загружены. Воссоздание тестовой выборки (seed 123, 70/30)...\n")
# ВАЖНО: Используем тот же seed, что и при обучении, для получения
# идентичной тестовой выборки.
set.seed(123)
train_index <- sample(1:nrow(dtm_df), 0.7 * nrow(dtm_df))

# Нам нужна *только* тестовая выборка для проверки
test_data  <- dtm_df[-train_index, ]

cat(paste("[2.2] Тестовая выборка создана. Строк:", nrow(test_data), "\n"))


# --- 3. ЗАГРУЗКА МОДЕЛЕЙ ---
cat("[3.0] Загрузка сохраненных моделей...\n")

if (!file.exists(model_path_rf) || !file.exists(model_path_gbm) || !file.exists(model_path_ada)) {
  stop("!!! ОШИБКА: Один или несколько файлов моделей .rds не найдены в 'models/ds10k/'")
}

rf_model  <- readRDS(model_path_rf)
gbm_model <- readRDS(model_path_gbm)
ada_model <- readRDS(model_path_ada)

cat("[3.1] Все 3 модели успешно загружены из 'models/ds10k/'.\n\n")


################################################################################
# ==== 4. ОЦЕНКА: МОДЕЛЬ 1 - RANDOM FOREST ====
################################################################################

cat("======== 1. ОЦЕНКА: RANDOM FOREST ========\n")
# --- Прогнозы (классы и вероятности) ---
rf_predictions <- predict(rf_model, test_data, type = "class")
rf_probs <- predict(rf_model, test_data, type = "prob")[, "positive"]

# --- Метрики ---
rf_accuracy <- mean(rf_predictions == test_data$sentiment)
rf_roc <- roc(test_data$sentiment, rf_probs, levels = c("negative", "positive"), quiet = TRUE)
rf_auc <- as.numeric(auc(rf_roc))

# --- Вывод ---
cat("📊 Random Forest (Wildberries) confusion matrix:\n")
print(CrossTable(x = rf_predictions, y = test_data$sentiment, prop.chisq = FALSE, prop.c = FALSE, prop.r = FALSE, prop.t = FALSE))

cat("\n✅ RF Accuracy:", round(rf_accuracy, 4), "\n")
cat("✅ RF AUC:", round(rf_auc, 4), "\n")


################################################################################
# ==== 5. ОЦЕНКА: МОДЕЛЬ 2 - GRADIENT BOOSTING (GBM) ====
################################################################################

cat("\n======== 2. ОЦЕНКА: GRADIENT BOOSTING (GBM) ========\n")

# --- Подготовка данных для GBM (нужен числовой 'label') ---
# (Как и в оригинальном скрипте)
gbm_test_data  <- test_data
gbm_test_data$label  <- ifelse(gbm_test_data$sentiment == "positive", 1, 0)

# --- Определение лучшей итерации ---
best_iter <- gbm.perf(gbm_model, method = "cv", plot.it = FALSE)
cat(paste("[i] Оптимальное число деревьев (по CV):", best_iter, "\n"))

# --- Прогнозы (вероятности и классы) ---
pred_probs_gbm <- predict(
  gbm_model,
  newdata = gbm_test_data,
  n.trees = best_iter,
  type = "response"
)
pred_class_gbm <- ifelse(pred_probs_gbm > 0.5, "positive", "negative")

# --- Метрики ---
conf_mat_gbm <- confusionMatrix(
  data = as.factor(pred_class_gbm),
  reference = gbm_test_data$sentiment,
  positive = "positive"
)
gbm_accuracy <- as.numeric(conf_mat_gbm$overall['Accuracy'])
gbm_roc <- roc(gbm_test_data$sentiment, pred_probs_gbm, levels = c("negative", "positive"), quiet = TRUE)
gbm_auc <- as.numeric(auc(gbm_roc))

# --- Вывод ---
print(conf_mat_gbm$table)
cat("\n✅ GBM Accuracy:", round(gbm_accuracy, 4), "\n")
cat("✅ GBM AUC:", round(gbm_auc, 4), "\n")


################################################################################
# ==== 6. ОЦЕНКА: МОДЕЛЬ 3 - ADABOOST (adabag) ====
################################################################################

cat("\n======== 3. ОЦЕНКА: ADABOOST (adabag) ========\n")

# --- Прогнозы (классы и вероятности) ---
pred_ada <- predict.boosting(ada_model, newdata = test_data)
pred_class_ada <- pred_ada$class

# --- ИСПРАВЛЕНИЕ ---
# Ошибка 'dimnames' означает, что у столбцов нет имен.
# Обращаемся по индексу. "positive" - это 2-й уровень фактора (после "negative").
# Вероятность класса "positive" (обычно 2-й столбец)
pred_probs_ada <- pred_ada$prob[, 2] 

# --- Метрики ---
conf_mat_ada <- confusionMatrix(
  data = as.factor(pred_class_ada),
  reference = test_data$sentiment,
  positive = "positive"
)
ada_accuracy <- as.numeric(conf_mat_ada$overall['Accuracy'])
ada_roc <- roc(test_data$sentiment, pred_probs_ada, levels = c("negative", "positive"), quiet = TRUE)
ada_auc <- as.numeric(auc(ada_roc))

# --- Вывод ---
print(conf_mat_ada$table)
cat("\n✅ AdaBoost Accuracy:", round(ada_accuracy, 4), "\n")
cat("✅ AdaBoost AUC:", round(ada_auc, 4), "\n")


################################################################################
# ==== 7. СРАВНЕНИЕ РЕЗУЛЬТАТОВ ====
################################################################################

cat("\n\n================= ФИНАЛЬНАЯ СВЕРКА =================\n\n")

# Создаем итоговый data.frame для наглядного сравнения
results_df <- data.frame(
  Model = c("Random Forest", "Gradient Boosting (GBM)", "AdaBoost"),
  Accuracy = c(rf_accuracy, gbm_accuracy, ada_accuracy),
  AUC = c(rf_auc, gbm_auc, ada_auc)
)

# Сортируем по Accuracy (от лучшей к худшей)
results_df <- results_df[order(-results_df$Accuracy), ]

# Устанавливаем форматирование для вывода
rownames(results_df) <- NULL
results_df$Accuracy <- round(results_df$Accuracy, 4)
results_df$AUC <- round(results_df$AUC, 4)

print(results_df)

cat("\n======================================================\n")
cat("Скрипт проверки завершен.\n")

