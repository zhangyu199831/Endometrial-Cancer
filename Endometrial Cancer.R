###LASSO####
rm(list = ls())
library(survival)
library(glmnet)
library(timeROC)
library(ggplot2)
set.seed(115)

# 数据加载与预处理
data <- read.csv("C:/Users/PC/Desktop/R.csv", header = TRUE)
credit_df <- na.omit(data)  # 删除缺失值

# 划分训练集/测试集 (70%训练, 30%测试)
index <- sample(1:nrow(credit_df), size = round(0.9*nrow(credit_df)), replace = FALSE)
train_df <- credit_df[index, ]
test_df <- credit_df[-index, ]
cat("训练集维度:", dim(train_df), "\n测试集维度:", dim(test_df), "\n")

# 准备矩阵数据 (根据实际数据调整列范围)
x_train <- as.matrix(train_df[, 3:ncol(train_df)])  # 从第3列开始为特征
y_train <- Surv(train_df$time, train_df$status)    # 生存对象

# 拟合LASSO Cox模型
lasso_fit <- glmnet(x_train, y_train, family = "cox", alpha = 1, nlambda = 100)

# 交叉验证选择λ值
cv_fit <- cv.glmnet(x_train, y_train, 
                    family = "cox",
                    type.measure = "C",    # 使用C-index作为评估指标
                    nfolds = 10,           # 10折交叉验证
                    alpha = 1,
                    parallel = TRUE)       # 启用并行计算

# 可视化结果 ---------------------------------------------------
# 1. λ路径图
plot(lasso_fit, xvar = "lambda", main = "LASSO系数路径")
abline(v = log(cv_fit$lambda.min), lty = 2, col = "red")
abline(v = log(cv_fit$lambda.1se), lty = 2, col = "blue")

# 2. 交叉验证误差图
plot(cv_fit)
abline(v = log(cv_fit$lambda.min), col = "red", lty = 2)
abline(v = log(cv_fit$lambda.1se), col = "blue", lty = 2)
legend("topright", legend = c("lambda.min", "lambda.1se"),
       col = c("red", "blue"), lty = 2, cex = 0.8)

# 3. 双λ值结果对比
par(mfrow = c(1,2))
plot(cv_fit$glmnet.fit, xvar = "lambda", main = "lambda.min")
abline(v = log(cv_fit$lambda.min), col = "red", lty = 2)
plot(cv_fit$glmnet.fit, xvar = "lambda", main = "lambda.1se")
abline(v = log(cv_fit$lambda.1se), col = "blue", lty = 2)

# 选择最佳λ值 --------------------------------------------------
lambda_opt <- cv_fit$lambda.min   # 精度优先 (预测能力更强)
# lambda_opt <- cv_fit$lambda.1se  # 简约优先 (变量更少)

cat("\n=== 最优λ值 ===\n",
    "lambda.min:", cv_fit$lambda.min, "\n",
    "lambda.1se:", cv_fit$lambda.1se, "\n",
    "选择使用的λ:", lambda_opt, "\n")

# 提取最终模型系数
final_coef <- coef(cv_fit, s = lambda_opt)
selected_vars <- final_coef[which(final_coef != 0), ]
cat("\n=== 筛选出的变量 ===", "\n")
print(selected_vars)

# 模型评估 ----------------------------------------------------
# 在测试集上预测
x_test <- as.matrix(test_df[, 3:ncol(test_df)])
lp_score <- predict(cv_fit, newx = x_test, s = lambda_opt, type = "link")

# 计算C-index
test_df$risk_score <- as.numeric(lp_score)
cox_model <- coxph(Surv(time, status) ~ risk_score, data = test_df)
c_index <- summary(cox_model)$concordance[1]
cat("\n测试集C-index =", round(c_index, 3), "\n")

# 时间依赖ROC曲线 (1年生存率)
roc_data <- timeROC(T = test_df$time,
                    delta = test_df$status,
                    marker = test_df$risk_score,
                    cause = 1,
                    times = 365,   # 1年ROC
                    ROC = TRUE)

plot(roc_data, time = 365, title = FALSE, col = "red")
legend("bottomright", 
       paste("1-Year AUC =", round(roc_data$AUC[2], 3)), 
       col = "red", lwd = 2)

# 保存重要变量
selected_features <- names(selected_vars)
#write.csv(selected_features, "selected_variables.csv", row.names = FALSE)

# 保存模型
#saveRDS(cv_fit, "lasso_cox_model.rds")


#aorsf####
# 加载必要的包
library(aorsf)
library(survival)
library(ggplot2)
library(mlr3)
library(mlr3proba)
library(mlr3tuning)
library(mlr3learners)
library(mlr3extralearners)
library(mlr3viz)

# 1. 数据准备 ----
data <- read.csv("C:/Users/PC/Desktop/R.csv", header=TRUE, check.names=F)
names(data) <- make.names(names(data)) # 清理变量名

# 创建生存任务
task_train <- as_task_surv(
  x = data,
  time = "time",
  event = "status",
  id = "Training_Set"
)

# 2. 定义学习器并设置调优参数 ----
learner <- lrn(
  "surv.aorsf",
  # 可调参数
  mtry = to_tune(2, 20),
  n_tree = to_tune(100, 500),
  leaf_min_obs = to_tune(5, 20),
  split_min_obs = to_tune(10, 30),
  sample_fraction = to_tune(0.5, 0.8),
  control_type = to_tune(c("fast", "cph")),
  
  # 固定参数
  importance = "permute",
  split_rule = "logrank",
  oobag_pred_type = "surv"
)

# 3. 定义评估指标 (修正：为每个指标指定唯一ID) ----
measures <- list(
  msr("surv.cindex", id = "cindex"),                  # 主要优化指标
  msr("surv.uno_auc", times = 12, id = "auc_1yr"),    # 1年AUC
  msr("surv.uno_auc", times = 12*3, id = "auc_3yr"),  # 3年AUC
  msr("surv.uno_auc", times = 12*5, id = "auc_5yr")   # 5年AUC
)

# 4. 设置自动调优器 ----
at <- auto_tuner(
  tuner = tnr("random_search"),
  learner = learner,
  resampling = rsmp("cv", folds = 5),
  measure = msr("surv.cindex"),
  term_evals = 50,
  store_models = TRUE
)

# 5. 执行调优 ----
set.seed(123)
at$train(task_train)

# 查看最佳参数
print(at$tuning_result)

# 6. 使用最佳参数训练最终模型 ----
final_learner <- lrn("surv.aorsf")
final_learner$param_set$values <- at$tuning_result$learner_param_vals[[1]]
final_learner$train(task_train)

# 7. 性能评估 (已修正指标ID问题) ----
resampling <- rsmp("cv", folds = 5)
rr <- resample(task_train, final_learner, resampling)

# 计算各项指标 (现在可以正常运行)
performance_metrics <- rr$aggregate(measures)
print(performance_metrics)

# 可选：可视化结果
autoplot(rr, measure = msr("surv.cindex"))


# 8. 可视化特征重要性 ----
if(!is.null(final_learner$importance())) {
  importance <- final_learner$importance()
  importance_df <- data.frame(
    feature = names(importance),
    importance = importance
  )
  importance_df <- importance_df[order(-importance_df$importance), ]
  
  ggplot(importance_df, aes(x = reorder(feature, importance), y = importance)) +
    geom_col(fill = "steelblue") +
    coord_flip() +
    labs(x = "Feature", y = "Importance", title = "Feature Importance") +
    theme_minimal()
}

# 9. 保存模型和结果 ----
#saveRDS(final_learner, "final_aorsf_model.rds")
#write.csv(performance_metrics, "performance_metrics.csv")


# 10. 时间依赖性AUC曲线----
if (requireNamespace("survAUC", quietly = TRUE)) {
  # 确保安装了survAUC包
  if (!require("survAUC", character.only = TRUE)) {
    install.packages("survAUC")
    library(survAUC)
  }
  
  # 获取预测结果
  pred <- final_learner$predict(task_train)
  
  # 提取生存时间和事件状态
  time <- data$time
  status <- data$status
  
  # 定义时间点序列（确保在数据范围内）
  times <- seq(min(time), max(time), length.out = 100)
  times <- times[times <= max(time)]
  
  # 对于aorsf模型，获取风险分数（根据实际模型输出调整）
  # 尝试不同的风险分数提取方式
  if ("lp" %in% names(pred)) {
    risk_score <- pred$lp  # 线性预测值
  } else if ("response" %in% names(pred)) {
    risk_score <- pred$response  # 响应值
  } else {
    risk_score <- as.numeric(pred$distr)  # 分布值转换为数值
  }
  
  # 计算时间依赖性AUC（使用函数预期的参数格式）
  auc_values <- sapply(times, function(t) {
    # 确保在每个时间点都有足够的事件发生
    if (sum(time <= t & status == 1) >= 1) {
      AUC.uno(
        X = risk_score,          # 风险分数/预测值
        Y = time,                # 生存时间
        delta = status,          # 事件状态(1=事件发生,0=删失)
        t = t                    # 评估时间点
      )
    } else {
      NA  # 如果该时间点没有事件，返回NA
    }
  })
  
  # 移除可能的NA值
  valid_indices <- !is.na(auc_values)
  times <- times[valid_indices]
  auc_values <- auc_values[valid_indices]
  
  # 绘制AUC曲线
  if (length(times) > 0) {
    ggplot(data.frame(Time = times, AUC = auc_values), aes(x = Time, y = AUC)) +
      geom_line(color = "blue", linewidth = 1) +
      geom_hline(yintercept = 0.5, linetype = "dashed", color = "red") +
      labs(
        title = "时间依赖性AUC曲线",
        x = "时间",
        y = "AUC值"
      ) +
      ylim(0.5, 1.0) +
      theme_minimal() +
      theme(plot.title = element_text(hjust = 0.5))
  } else {
    message("没有足够的事件数据来计算AUC值")
  }
} else {
  message("请安装survAUC包以绘制时间依赖性AUC曲线: install.packages('survAUC')")
}

#11. 验证集----
# 1. 导入并预处理验证集数据
data2 <- read.csv("C:/Users/PC/Desktop/data2.csv", header = TRUE, check.names = FALSE)
names(data2) <- make.names(names(data2))  # 保持与训练集一致的变量名处理方式

# 创建验证集生存任务（确保与训练集变量名和格式完全匹配）
task_test <- as_task_surv(
  x = data2,
  time = "time",       # 需与训练集时间变量名一致
  event = "status",    # 需与训练集结局变量名一致
  id = "Validation_Set"
)

# 2. 使用最终模型在验证集上进行预测
# 生成生存概率预测（用于计算AUC）
pred <- final_learner$predict(task_test)

# 3. 计算验证集性能指标
# 计算C指数
cindex_test <- msr("surv.cindex")$score(pred)

# 计算1年、3年、5年Uno's AUC（需确保时间单位与训练集一致，此处假设为月份）
auc_1yr_test <- msr("surv.uno_auc", times = 12)$score(pred)    # 12个月=1年
auc_3yr_test <- msr("surv.uno_auc", times = 12*3)$score(pred)  # 36个月=3年
auc_5yr_test <- msr("surv.uno_auc", times = 12*5)$score(pred)  # 60个月=5年

# 4. 整合验证集结果并输出
validation_metrics <- data.frame(
  Metric = c("C-index", "1年AUC", "3年AUC", "5年AUC"),
  Value = c(cindex_test, auc_1yr_test, auc_3yr_test, auc_5yr_test)
)
print(validation_metrics)

# 5. 可视化验证集与训练集性能对比（增强结果展示）
# 提取训练集交叉验证指标（假设已保存）
train_metrics <- data.frame(
  Metric = c("C-index", "1年AUC", "3年AUC", "5年AUC"),
  Value = c(performance_metrics$cindex, 
            performance_metrics$auc_1yr, 
            performance_metrics$auc_3yr, 
            performance_metrics$auc_5yr),
  Dataset = "Training Set"
)

# 整合验证集指标
validation_metrics$Dataset <- "Validation Set"

# 合并数据并绘图
library(ggplot2)
all_metrics <- rbind(train_metrics, validation_metrics)

ggplot(all_metrics, aes(x = Metric, y = Value, fill = Dataset)) +
  geom_col(position = position_dodge(0.8), width = 0.7) +
  geom_text(aes(label = sprintf("%.3f", Value)), 
            position = position_dodge(0.8), vjust = -0.3, size = 3.5) +
  ylim(0.5, 1.0) +  # 生存分析指标合理范围
  labs(title = "模型在训练集与验证集上的性能对比",
       x = "评估指标", y = "指标值", fill = "数据集") +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5))




#Bart####
# 加载必要的包
library(survival)
library(ggplot2)
library(mlr3)
library(mlr3proba)
library(mlr3tuning)
library(mlr3learners)
library(mlr3extralearners)
library(mlr3viz)
library(dbarts)
library(BART)


# 1. 数据准备与预处理 ----
data <- read.csv("C:/Users/PC/Desktop/R.csv", header=TRUE, check.names=F)
names(data) <- make.names(names(data)) # 清理变量名

# 检查数据完整性
summary(data)
table(data$status) # 确保事件比例合理

# 创建生存任务
task_train <- as_task_surv(
  x = data,
  time = "time",
  event = "status",
  id = "Training_Set"
)

# 2. 定义BART学习器并设置调优参数 ----
learner <- lrn(
  "surv.bart",
  # 可调参数 (基于文献推荐范围)
  ntree = to_tune(50, 200),        # 树的数量 (文献推荐50-200)
  k = to_tune(1, 3),               # 控制先验的k参数 (文献推荐1-3)
  power = to_tune(1, 2),           # 树的深度参数 (文献推荐1-2)
  base = to_tune(0.8, 0.95),       # 树的先验基概率 (文献推荐0.8-0.95)
  ndpost = 1000L,                  # MCMC后验样本数
  
  # 固定参数 (根据BART包实际要求调整)
  keepevery = 1L,                  # 保留每次迭代
  nskip = 100L,                    # 初始burn-in迭代次数
  printevery = 1000L               # 设置为大数值减少输出
  # 移除了无效的verbose参数
)

# 验证参数设置
print(learner$param_set)


# 3. 定义评估指标 ----
measures <- list(
  msr("surv.cindex", id = "cindex"),                  # 主要优化指标
  msr("surv.uno_auc", times = 12, id = "auc_1yr"),    # 1年AUC
  msr("surv.uno_auc", times = 12*3, id = "auc_3yr"),  # 3年AUC
  msr("surv.uno_auc", times = 12*5, id = "auc_5yr")   # 5年AUC
)

# 4. 设置自动调优器 ----
# 确保已安装并行计算包
if (!require("future")) install.packages("future")
library(future)
plan(multisession, workers = availableCores() - 1)

at <- auto_tuner(
  tuner = tnr("random_search"),  # 先用随机搜索确保稳定性
  learner = learner,
  resampling = rsmp("cv", folds = 5),
  measure = msr("surv.cindex"),
  term_evals = 30,
  store_models = TRUE
)

# 5. 执行调优 ----
set.seed(123)
at$train(task_train)

# 查看最佳参数
print(at$tuning_result)

# 可视化调优过程
if (requireNamespace("mlr3tuning")) {
  library(mlr3tuning)
  autoplot(at$tuning_instance)
}

# 6. 使用最佳参数训练最终模型 ----
final_learner <- lrn("surv.bart")
final_learner$param_set$values <- at$tuning_result$learner_param_vals[[1]]
final_learner$train(task_train)

# 7. 性能评估 ----
resampling <- rsmp("cv", folds = 5)
rr <- resample(task_train, final_learner, resampling)

# 计算各项指标
performance_metrics <- rr$aggregate(measures)
print(performance_metrics)

# 可视化交叉验证结果
autoplot(rr, measure = msr("surv.cindex")) +
  ggtitle("Cross-validated C-index Performance") +
  theme_minimal()

# 8. 生存曲线可视化 ----
# 获取预测生存概率
pred <- final_learner$predict(task_train)

# 选择代表性样本进行可视化
set.seed(123)
sample_ids <- sample(1:task_train$nrow, min(10, task_train$nrow))
pred_surv <- pred$distr$survival(pred$distr$times)

# 创建生存曲线数据框
surv_data <- data.frame(
  time = rep(pred$distr$times, length(sample_ids)),
  surv = as.vector(t(pred_surv[sample_ids, ])),
  id = rep(sample_ids, each = length(pred$distr$times))
)

# 绘制生存曲线
ggplot(surv_data, aes(x = time, y = surv, group = id)) +
  geom_line(alpha = 0.6) +
  labs(title = "Predicted Survival Curves for Selected Patients",
       x = "Time", y = "Survival Probability") +
  theme_minimal()

# 9. 时间依赖性ROC分析 ----
if (requireNamespace("survivalROC", quietly = TRUE)) {
  library(survivalROC)
  
  # 获取风险评分 (BART通常输出生存概率，需要转换为风险评分)
  risk_scores <- 1 - pred$distr$survival(12) # 使用1年生存概率作为风险评分
  
  # 定义评估时间点
  times <- quantile(data$time[data$status == 1], probs = seq(0.1, 0.9, 0.1))
  
  # 计算时间依赖性ROC
  roc_data <- lapply(times, function(t) {
    roc <- survivalROC(
      Stime = data$time,
      status = data$status,
      marker = risk_scores,
      predict.time = t,
      method = "NNE",
      span = 0.25 * nrow(data)^(-0.20)
    )
    data.frame(
      time = t,
      fpr = roc$FP,
      tpr = roc$TP
    )
  })
  
  # 合并ROC数据
  roc_df <- do.call(rbind, roc_data)
  
  # 绘制时间依赖性ROC曲线
  ggplot(roc_df, aes(x = fpr, y = tpr, group = time, color = time)) +
    geom_line() +
    geom_abline(intercept = 0, slope = 1, linetype = "dashed") +
    scale_color_gradient(low = "blue", high = "red") +
    labs(title = "Time-dependent ROC Curves",
         x = "False Positive Rate",
         y = "True Positive Rate",
         color = "Time") +
    theme_minimal()
}

# 10. 验证集评估 ----
# 导入验证集数据
data2 <- read.csv("C:/Users/PC/Desktop/data2.csv", header = TRUE, check.names = FALSE)
names(data2) <- make.names(names(data2))

# 创建验证集任务
task_test <- as_task_surv(
  x = data2,
  time = "time",
  event = "status",
  id = "Validation_Set"
)

# 验证集预测
pred_test <- final_learner$predict(task_test)

# 计算验证集指标
validation_metrics <- data.frame(
  Metric = c("C-index", "1年AUC", "3年AUC", "5年AUC"),
  Value = c(
    msr("surv.cindex")$score(pred_test),
    msr("surv.uno_auc", times = 12)$score(pred_test),
    msr("surv.uno_auc", times = 12*3)$score(pred_test),
    msr("surv.uno_auc", times = 12*5)$score(pred_test)
  )
)

# 输出验证结果
print(validation_metrics)

# 11. 模型解释与报告 ----
# 生成模型性能报告
performance_report <- data.frame(
  Dataset = c("Training (CV)", "Validation"),
  Cindex = c(performance_metrics$cindex, validation_metrics$Value[1]),
  AUC_1yr = c(performance_metrics$auc_1yr, validation_metrics$Value[2]),
  AUC_3yr = c(performance_metrics$auc_3yr, validation_metrics$Value[3]),
  AUC_5yr = c(performance_metrics$auc_5yr, validation_metrics$Value[4])
)

# 打印格式化报告
knitr::kable(performance_report, digits = 3, caption = "Model Performance Summary")

# 12. 保存结果 ----
saveRDS(final_learner, "final_bart_model.rds")
write.csv(performance_report, "performance_report.csv")




#DeepHit####
# 加载必要的包
library(mlr3)
library(mlr3proba)
library(mlr3tuning)
library(mlr3learners)
library(mlr3extralearners)
library(mlr3viz)
library(ggplot2)
library(survival)
library(dplyr)

# 1. 数据导入与初步处理 ----
data <- read.csv("C:/Users/PC/Desktop/R.csv", header=TRUE, check.names=FALSE)
names(data) <- make.names(names(data))  # 清理变量名

# 检查生存时间和事件变量的基本情况
cat("生存时间基本统计量:\n")
print(summary(data$time))
cat("\n事件发生情况 (0=截尾, 1=事件):\n")
print(table(data$status))

# 2. 时间变量离散化处理 (DeepHit模型必需步骤) ----
# 方法1: 等距分箱 (适用于时间分布相对均匀的情况)
# 设置分箱数量 (根据数据特点调整，通常10-20个区间)
n_bins <- 15
time_bins <- cut(
  data$time,
  breaks = n_bins,
  include.lowest = TRUE,
  dig.lab = 4  # 控制标签位数
)

# 方法2: 分位数分箱 (适用于时间分布不均匀的情况)
# 计算分位数断点 (避免重复值导致的区间问题)
# quantiles <- unique(quantile(data$time, probs = seq(0, 1, length.out = n_bins + 1)))
# time_bins <- cut(
#   data$time,
#   breaks = quantiles,
#   include.lowest = TRUE,
#   dig.lab = 4
# )

# 将离散化后的时间转换为数值型(整数编码)
data$time_discrete <- as.integer(time_bins)

# 检查离散化结果
cat("\n离散化后的时间区间分布:\n")
print(table(data$time_discrete))

# 3. 创建适用于DeepHit的生存任务 ----
task_train <- as_task_surv(
  x = data,
  time = "time_discrete",  # 使用离散化后的时间变量
  event = "status",
  id = "Training_Set"
)

# 查看任务信息，确认时间变量为离散型
cat("\n生存任务信息:\n")
print(task_train)


# 4. 定义DeepHit学习器并设置调优参数 ----
# 参考：Lee et al. (2018) DeepHit: A Deep Learning Approach to Survival Analysis
learner <- lrn(
  "surv.deephit",
  # 网络结构参数
  num_nodes = to_tune(list(c(32, 32), c(64, 64), c(128, 64))), # 隐藏层结构
  dropout = to_tune(0.1, 0.5),           # dropout率
  batch_norm = to_tune(c(TRUE, FALSE)),  # 是否使用batch normalization
  
  # 训练参数
  epochs = to_tune(50, 150),             # 训练轮数
  batch_size = to_tune(32, 256),         # 批量大小
  learning_rate = to_tune(1e-4, 1e-2),   # 学习率
  
  # 损失函数参数
  alpha = to_tune(0.1, 0.5),             # 联合损失中的censoring损失权重
  sigma = to_tune(0.1, 0.5),             # ranking损失中的平滑参数
  
  # 固定参数
  early_stopping = TRUE,                 # 启用早停
  patience = 10L,                        # 早停耐心值
  optimizer = "adam",                    # 优化器选择
  device = "cpu",                        # 使用CPU训练
  verbose = FALSE
)

# 定义评估指标
measures <- list(
  msr("surv.cindex", id = "cindex"),                  # 主要优化指标
  msr("surv.uno_auc", times = 12, id = "auc_1yr"),    # 1年AUC
  msr("surv.uno_auc", times = 12*3, id = "auc_3yr"),  # 3年AUC
  msr("surv.uno_auc", times = 12*5, id = "auc_5yr")   # 5年AUC
)

# 5. 设置自动调优器 (采用贝叶斯优化) ----
library(future)
plan(multisession, workers = availableCores() - 1)  # 并行计算

at <- auto_tuner(
  tuner = tnr("mbo"),  # 贝叶斯优化
  learner = learner,
  resampling = rsmp("cv", folds = 5),
  measure = msr("surv.cindex"),
  term_evals = 40,     # 评估次数
  terminator = trm("evals", n_evals = 40),
  store_models = TRUE
)

# 执行调优
set.seed(123)
design = generate_design_random(learner$param_set$search_space(), 10) # 初始设计点
at$tune(task_train, design = design)

# 查看最佳参数
print(at$tuning_result)

# 可视化调优过程
autoplot(at$tuning_instance) +
  ggtitle("DeepHit Hyperparameter Optimization Progress") +
  theme_minimal()

# 6. 使用最佳参数训练最终模型 ----
final_learner <- lrn("surv.deephit")
final_learner$param_set$values <- at$tuning_result$learner_param_vals[[1]]
final_learner$train(task_train)

# 7. 性能评估 ----
resampling <- rsmp("cv", folds = 5)
rr <- resample(task_train, final_learner, resampling)

# 计算各项指标
performance_metrics <- rr$aggregate(measures)
print(performance_metrics)

# 可视化交叉验证结果
autoplot(rr, measure = msr("surv.cindex")) +
  ggtitle("Cross-validated C-index Performance") +
  theme_minimal()

# 8. 生存曲线可视化 ----
# 获取预测生存概率
pred <- final_learner$predict(task_train)

# 选择代表性样本
set.seed(123)
sample_ids <- sample(1:task_train$nrow, min(10, task_train$nrow))
pred_surv <- pred$distr$survival(pred$distr$times)

# 创建生存曲线数据
surv_data <- data.frame(
  time = rep(pred$distr$times, length(sample_ids)),
  surv = as.vector(t(pred_surv[sample_ids, ])),
  id = rep(sample_ids, each = length(pred$distr$times))
)

# 绘制生存曲线
ggplot(surv_data, aes(x = time, y = surv, group = id)) +
  geom_line(alpha = 0.6) +
  labs(title = "DeepHit Predicted Survival Curves",
       x = "Time", y = "Survival Probability") +
  theme_minimal()

# 9. 验证集评估 ----
data2 <- read.csv("C:/Users/PC/Desktop/data2.csv", header=TRUE, check.names=F)
names(data2) <- make.names(names(data2))

task_test <- as_task_surv(
  x = data2,
  time = "time",
  event = "status",
  id = "Validation_Set"
)

# 验证集预测
pred_test <- final_learner$predict(task_test)

# 计算验证集指标
validation_metrics <- data.frame(
  Metric = c("C-index", "1年AUC", "3年AUC", "5年AUC"),
  Value = c(
    msr("surv.cindex")$score(pred_test),
    msr("surv.uno_auc", times = 12)$score(pred_test),
    msr("surv.uno_auc", times = 12*3)$score(pred_test),
    msr("surv.uno_auc", times = 12*5)$score(pred_test))
)

# 性能对比报告
performance_report <- data.frame(
  Dataset = c("Training (CV)", "Validation"),
  Cindex = c(performance_metrics$cindex, validation_metrics$Value[1]),
  AUC_1yr = c(performance_metrics$auc_1yr, validation_metrics$Value[2]),
  AUC_3yr = c(performance_metrics$auc_3yr, validation_metrics$Value[3]),
  AUC_5yr = c(performance_metrics$auc_5yr, validation_metrics$Value[4]))


# 保存结果
saveRDS(final_learner, "final_deephit_model.rds")
write.csv(performance_report, "deephit_performance_report.csv")




# DeepSurv####
# 加载必要包
library(mlr3)
library(mlr3proba)
library(mlr3tuning)
library(mlr3extralearners)
library(ggplot2)
library(survival)
library(dplyr)
library(future)

# 1. 数据准备与质控 ----
data <- read.csv("C:/Users/PC/Desktop/R.csv", header=TRUE, check.names=FALSE)
names(data) <- make.names(names(data))  # 规范化变量名

# 数据质量检查
cat("生存时间分布:\n")
print(summary(data$time))
cat("\n事件状态分布(0=删失, 1=事件):\n")
print(table(data$status))

# 缺失值处理
cat("\n缺失值统计:\n")
print(colSums(is.na(data)))
data <- na.omit(data)  # 删除含缺失值的记录

# 2. 创建生存分析任务 ----
task_train <- as_task_surv(
  x = data,
  time = "time",  # 连续型时间变量
  event = "status",
  id = "训练集"
)

# 特征标准化(神经网络必需步骤)
task_train <- po("scale")$train(list(task_train))[[1]]

# 3. 配置DeepSurv学习器与调优参数 ----
learner <- lrn(
  "surv.deepsurv",
  # 网络结构参数
  num_nodes = to_tune(list(c(32), c(64), c(32, 32), c(64, 32))), # 隐藏层结构
  dropout = to_tune(0.1, 0.5),           # dropout比例
  batch_norm = to_tune(c(TRUE, FALSE)),  # 是否使用批标准化
  
  # 训练参数
  epochs = to_tune(50, 200),             # 训练轮数
  batch_size = to_tune(32, 128),         # 批大小
  learning_rate = to_tune(1e-4, 1e-2),   # 学习率
  weight_decay = to_tune(1e-6, 1e-3),    # L2正则化系数
  
  # 早停设置
  early_stopping = TRUE,
  patience = 15L,                        # 早停耐心值
  optimizer = "adam",                    # 优化器选择
  
  # 计算设备配置
  device = ifelse(availableCores() > 4, "cuda", "cpu"), # 自动选择GPU/CPU
  verbose = FALSE
)

# 4. 定义评估指标 ----
metrics <- list(
  msr("surv.cindex", id = "C指数"),                   # 主要优化指标
  msr("surv.graf", id = "综合Brier分数"),            # 校准度指标
  msr("surv.uno_auc", times = 12, id = "1年AUC"),    # 1年时间依赖性AUC
  msr("surv.uno_auc", times = 36, id = "3年AUC"),    # 3年AUC
  msr("surv.uno_auc", times = 60, id = "5年AUC")     # 5年AUC
)

# 5. 超参数调优设置 ----
# 启用并行计算
plan(multisession, workers = availableCores() - 1)  

# 配置贝叶斯优化器
tuner <- tnr("mbo",
             initial_design = 10,  # 初始设计点数量
             surrogate = srlrn(lrn("regr.km", nugget.stability = 1e-8)), # 高斯过程代理模型
             acq_function = acqf("ei")  # 期望改进采集函数
)

# 创建自动调优器
at <- auto_tuner(
  tuner = tuner,
  learner = learner,
  resampling = rsmp("cv", folds = 5),  # 5折交叉验证
  measure = msr("surv.cindex"),        # 以C指数为主要优化指标
  term_evals = 50,                     # 总评估次数
  store_models = TRUE
)

# 执行调优(设置随机种子保证可重复性)
set.seed(123)
at$train(task_train)

# 6. 调优结果分析 ----
# 查看最佳参数组合
best_params <- at$tuning_result$learner_param_vals[[1]]
cat("\n最优参数组合:\n")
print(best_params)

# 绘制调优过程曲线
autoplot(at$tuning_instance) +
  ggtitle("DeepSurv超参数优化过程") +
  theme_minimal()

# 7. 训练最终模型 ----
final_model <- lrn("surv.deepsurv")
final_model$param_set$values <- best_params
final_model$train(task_train)

# 8. 模型性能评估 ----
# 交叉验证性能
cv_res <- resample(task_train, final_model, rsmp("cv", folds = 5))
perf_metrics <- cv_res$aggregate(metrics)
cat("\n交叉验证性能:\n")
print(perf_metrics)

# 可视化C指数分布
autoplot(cv_res, measure = msr("surv.cindex")) +
  ggtitle("交叉验证C指数分布") +
  theme_minimal()

# 9. 模型解释性分析 ----
# 特征重要性评估
feature_importance <- mlr3::importance(final_model, task = task_train)
imp_df <- data.frame(
  特征 = names(feature_importance),
  重要性 = unname(feature_importance)
)

# 绘制特征重要性图
ggplot(imp_df, aes(x = reorder(特征, 重要性), y = 重要性)) +
  geom_col(fill = "steelblue") +
  coord_flip() +
  labs(title = "DeepSurv特征重要性排序", x = "", y = "重要性得分") +
  theme_minimal()

# 10. 外部验证集评估 ----
val_data <- read.csv("C:/Users/PC/Desktop/data2.csv", header=TRUE, check.names=FALSE)
names(val_data) <- make.names(names(val_data))
val_data <- na.omit(val_data)

# 创建验证任务(应用相同的预处理)
task_val <- as_task_surv(
  x = val_data,
  time = "time",
  event = "status",
  id = "验证集"
)
task_val <- po("scale")$predict(list(task_val))[[1]]

# 验证集预测与评估
val_pred <- final_model$predict(task_val)
val_results <- data.frame(
  指标 = c("C指数", "综合Brier分数", "1年AUC", "3年AUC", "5年AUC"),
  值 = c(
    msr("surv.cindex")$score(val_pred),
    msr("surv.graf")$score(val_pred),
    msr("surv.uno_auc", times = 12)$score(val_pred),
    msr("surv.uno_auc", times = 36)$score(val_pred),
    msr("surv.uno_auc", times = 60)$score(val_pred))
)

cat("\n验证集性能:\n")
print(val_results)

# 11. 生存曲线可视化 ----
# 获取训练集预测生存曲线
train_pred <- final_model$predict(task_train)
surv_times <- train_pred$distr$times
surv_probs <- train_pred$distr$survival(surv_times)

# 选择代表性样本
set.seed(123)
sample_ids <- sample(1:task_train$nrow, min(20, task_train$nrow))

# 准备绘图数据
plot_data <- data.frame(
  时间 = rep(surv_times, length(sample_ids)),
  生存率 = as.vector(t(surv_probs[sample_ids, ])),
  样本ID = factor(rep(sample_ids, each = length(surv_times)))
)

# 绘制生存曲线
ggplot(plot_data, aes(x = 时间, y = 生存率, group = 样本ID, color = 样本ID)) +
  geom_line(alpha = 0.7) +
  labs(title = "DeepSurv预测生存曲线",
       x = "时间", y = "生存概率") +
  theme_minimal() +
  theme(legend.position = "none")

# 12. 风险分层分析 ----
# 基于风险得分进行三分位分层
risk_scores <- train_pred$crank
risk_groups <- cut(risk_scores,
                   breaks = quantile(risk_scores, probs = c(0, 0.33, 0.66, 1)),
                   labels = c("低风险", "中风险", "高风险"),
                   include.lowest = TRUE)

# 准备KM分析数据
km_data <- data.frame(
  时间 = data$time,
  状态 = data$status,
  风险组 = risk_groups
)

# 执行Kaplan-Meier分析
km_fit <- survfit(Surv(时间, 状态) ~ 风险组, data = km_data)

# 绘制KM曲线
ggsurvplot(km_fit, data = km_data,
           pval = TRUE, conf.int = TRUE,
           risk.table = TRUE,
           title = "DeepSurv风险分层的Kaplan-Meier分析",
           xlab = "时间",
           ylab = "生存概率",
           legend.title = "风险组",
           palette = c("#2E9FDF", "#E7B800", "#FC4E07"),
           ggtheme = theme_minimal())

# 13. 结果保存 ----
# 保存最终模型
saveRDS(final_model, "final_deepsurv_model.rds")

# 保存性能结果
write.csv(data.frame(
  数据集 = c("训练集(CV)", "验证集"),
  C指数 = c(perf_metrics$C指数, val_results$值[1]),
  综合Brier分数 = c(perf_metrics$综合Brier分数, val_results$值[2]),
  AUC_1年 = c(perf_metrics$'1年AUC', val_results$值[3]),
  AUC_3年 = c(perf_metrics$'3年AUC', val_results$值[4]),
  AUC_5年 = c(perf_metrics$'5年AUC', val_results$值[5])),
  file = "deepsurv_performance.csv", row.names = FALSE)


#Dnnsurv####
# 1. 加载必要的包及版本控制 ----
library(mlr3)               # v0.14.0
library(mlr3proba)          # v0.4.1
library(mlr3tuning)         # v0.17.0
library(mlr3learners)       # v0.5.6
library(mlr3extralearners)  # v0.8.1
library(mlr3viz)            # v0.6.1
library(mlr3pipelines)      # v0.4.1
library(ggplot2)            # v3.4.2
library(survival)           # v3.5-5
library(dplyr)              # v1.1.2
library(future)             # v1.32.0
library(DALEXtra)           # v2.0.1
library(gridExtra)          # v2.3
library(ggpubr)             # v0.6.0

# 检查并安装必要的额外学习器
if (!"surv.dnnsurv" %in% mlr_learners$keys()) {
  install_learners("surv.dnnsurv")
}

# 2. 数据导入与预处理 ----
## 2.1 数据导入与基本验证
data <- read.csv("C:/Users/PC/Desktop/R.csv", header=TRUE, check.names=FALSE)

# 数据验证：检查关键变量存在性
required_vars <- c("time", "status")
if (!all(required_vars %in% colnames(data))) {
  stop(paste("缺失必要变量:", paste(setdiff(required_vars, colnames(data)), collapse = ", ")))
}

# 清理变量名（确保兼容性）
original_names <- colnames(data)
data <- rename_with(data, make.names)
colname_mapping <- data.frame(original = original_names, cleaned = colnames(data))
write.csv(colname_mapping, "variable_name_mapping.csv", row.names = FALSE)

## 2.2 数据质量评估
# 生存数据基本统计
cat("=== 生存数据质量评估 ===\n")
cat("生存时间分布:\n")
time_stats <- summary(data$time)
print(time_stats)

cat("\n事件发生情况 (0=截尾, 1=事件):\n")
event_table <- table(data$status)
print(event_table)
cat(paste("事件发生率:", round(prop.table(event_table)[2] * 100, 1), "%\n"))

# 缺失值分析
missing <- colMeans(is.na(data)) * 100
missing_vars <- missing[missing > 0]
if (length(missing_vars) > 0) {
  cat("\n缺失值比例 > 0% 的变量:\n")
  print(round(missing_vars, 2))
} else {
  cat("\n所有变量均无缺失值\n")
}

# 异常值检测（连续变量）
numeric_vars <- sapply(data, is.numeric)
if (any(numeric_vars)) {
  outlier_check <- function(x) {
    q <- quantile(x, c(0.25, 0.75), na.rm = TRUE)
    iqr <- q[2] - q[1]
    sum(x < (q[1] - 1.5 * iqr) | x > (q[2] + 1.5 * iqr), na.rm = TRUE) / length(x) * 100
  }
  
  outlier_rates <- sapply(data[, numeric_vars, drop = FALSE], outlier_check)
  outlier_vars <- outlier_rates[outlier_rates > 5]  # 超过5%视为需关注
  if (length(outlier_vars) > 0) {
    cat("\n异常值比例 > 5% 的变量:\n")
    print(round(outlier_vars, 2))
  }
}

## 2.3 数据划分（训练集/内部验证集）
set.seed(1234)  # 确保可重复性
train_idx <- sample(nrow(data), size = 0.7 * nrow(data))
data_train <- data[train_idx, ]
data_val <- data[-train_idx, ]

# 保存划分结果
saveRDS(list(train = train_idx, val = setdiff(1:nrow(data), train_idx)), "data_partition.rds")

# 3. 创建生存分析任务 ----
task_train <- as_task_surv(
  x = data_train,
  time = "time",
  event = "status",
  id = "Training_Set"
)

task_val <- as_task_surv(
  x = data_val,
  time = "time",
  event = "status",
  id = "Internal_Validation_Set"
)

# 查看任务信息
cat("\n=== 生存分析任务信息 ===\n")
print(task_train)
print(task_val)

# 4. 数据预处理管道 ----
# 标准化预处理流程（确保可复现性）
preprocess <- po("encode", method = "treatment") %>>%  # 因子变量编码
  po("imputelearner", lrn("regr.rpart")) %>>%          # 缺失值插补
  po("filter", filter = flt("variance", filter.nan = TRUE)) %>>%  # 移除零方差特征
  po("scale") %>>%                                      # 标准化
  po("colapply", applicator = as.numeric)               # 确保数值类型

# 5. 定义DNNSurv学习器及调优参数 ----
# 参考Zhao & Feng (2020)的参数设置范围
learner <- lrn(
  "surv.dnnsurv",
  # 网络结构参数（科学文献常用范围）
  layers = to_tune(list(
    c(64, 64, 32),    # 中等复杂度
    c(128, 64),       # 中等复杂度
    c(256, 128, 64),  # 高复杂度
    c(32, 16)         # 低复杂度
  )),
  dropout = to_tune(0.1, 0.5, logscale = FALSE),        # dropout率
  activation = to_tune(c("relu", "tanh", "sigmoid")),   # 激活函数
  
  # 训练参数
  epochs = to_tune(50, 300, logscale = TRUE),           # 训练轮数
  batch_size = to_tune(c(16, 32, 64, 128)),             # 批量大小
  learning_rate = to_tune(1e-4, 1e-2, logscale = TRUE), # 学习率（log尺度搜索更高效）
  
  # 损失函数
  loss = to_tune(c("cox", "mtlr")),                     # 生存分析常用损失函数
  
  # 固定超参数（参考原文献设置）
  early_stop = TRUE,          # 启用早停（原参数名为early_stop而非early_stopping）
  patience = 20L,             # 早停耐心值
  optimizer = "adam",         # 优化器
  device = ifelse(gpu_available(), "gpu", "cpu"),       # 自动检测GPU
  verbose = FALSE,
  seed = 1234                 # 确保神经网络训练可复现
)

# 组合预处理与学习器
graph <- preprocess %>>% learner
graph_learner <- as_learner(graph)
graph_learner$id <- "dnnsurv_pipeline"

# 6. 超参数优化设置 ----
# 6.1 定义评估指标（多维度评估）
measures <- list(
  msr("surv.cindex", id = "cindex"),                  # 主要优化指标
  msr("surv.uno_auc", times = 12, id = "auc_1yr"),    # 1年AUC
  msr("surv.uno_auc", times = 36, id = "auc_3yr"),    # 3年AUC
  msr("surv.uno_auc", times = 60, id = "auc_5yr"),    # 5年AUC
  msr("surv.brier", times = c(12, 36, 60), id = "brier")  # Brier分数（补充指标）
)

# 6.2 交叉验证设置（分层抽样更适合生存数据）
cv5 <- rsmp("cv", folds = 5, stratify = TRUE)

# 6.3 贝叶斯优化配置
set.seed(5678)
at <- auto_tuner(
  tuner = tnr("mbo", 
              learner = lrn("regr.ranger", num.trees = 50),  # 代理模型
              terminator = trm("evals", n_evals = 50),
              acq_function = acqf("ei")                     # 期望改进算法
  ),
  learner = graph_learner,
  resampling = cv5,
  measure = msr("surv.cindex"),  # 主要优化指标
  term_evals = 50,
  store_models = TRUE,
  allow_hotstart = TRUE          # 热启动加速调优
)

# 7. 执行超参数优化 ----
# 并行计算设置（提高效率）
plan(multisession, workers = max(1, availableCores() - 2))  # 保留核心避免系统过载

# 初始设计点（提高优化效率）
initial_design <- generate_design_random(
  graph_learner$param_set$search_space(), 
  size = 15  # 初始样本量
)

# 执行调优
cat("\n=== 开始超参数优化 ===\n")
tune_result <- at$tune(task_train, design = initial_design)

# 保存调优结果
saveRDS(tune_result, "tuning_results.rds")

# 8. 调优结果分析 ----
## 8.1 最佳参数展示
cat("\n=== 最佳超参数 ===\n")
best_params <- at$tuning_result$learner_param_vals[[1]]
print(best_params)

## 8.2 调优过程可视化
p1 <- autoplot(at$tuning_instance, type = "performance") +
  ggtitle("超参数优化性能轨迹") +
  theme_minimal() + theme(legend.position = "bottom")

p2 <- autoplot(at$tuning_instance, type = "parameters") +
  ggtitle("超参数与性能关系") +
  theme_minimal() + theme(legend.position = "bottom")

ggsave("tuning_visualization.png", arrangeGrob(p1, p2, ncol = 1), 
       width = 10, height = 12, dpi = 300)

# 9. 最终模型训练与评估 ----
## 9.1 使用最佳参数训练模型
final_learner <- as_learner(graph)
final_learner$param_set$values <- best_params
final_learner$train(task_train)

## 9.2 交叉验证评估
cv_rr <- resample(task_train, final_learner, cv5)
cv_metrics <- cv_rr$aggregate(measures)

# 计算95%置信区间（SCI要求）
cv_ci <- map_dfr(measures, function(m) {
  scores <- cv_rr$score(m)[[m$id]]
  data.frame(
    metric = m$id,
    mean = mean(scores),
    lower = quantile(scores, 0.025),
    upper = quantile(scores, 0.975)
  )
})

## 9.3 内部验证集评估
val_pred <- final_learner$predict(task_val)
val_metrics <- map_dfr(measures, function(m) {
  data.frame(
    metric = m$id,
    value = m$score(val_pred)
  )
})

# 10. 模型性能报告 ----
## 10.1 综合性能表格
performance_table <- cv_ci %>%
  left_join(val_metrics, by = "metric", suffix = c("_cv", "_val")) %>%
  mutate(
    cv_result = sprintf("%.3f (%.3f-%.3f)", mean, lower, upper),
    val_result = sprintf("%.3f", value)
  ) %>%
  select(metric, cv_result, val_result)

cat("\n=== 模型性能报告 ===\n")
print(performance_table)
write.csv(performance_table, "performance_summary.csv", row.names = FALSE)

## 10.2 性能可视化
metrics_plot <- performance_table %>%
  mutate(
    cv_mean = as.numeric(sub("(.*)\\(.*", "\\1", cv_result)),
    cv_lower = as.numeric(sub(".*\\((.*)-.*", "\\1", cv_result)),
    cv_upper = as.numeric(sub(".*-(.*)\\)", "\\1", cv_result)),
    val = as.numeric(val_result)
  ) %>%
  ggplot(aes(x = metric)) +
  geom_pointrange(aes(y = cv_mean, ymin = cv_lower, ymax = cv_upper), 
                  color = "blue", size = 0.7, position = position_dodge(0.3)) +
  geom_point(aes(y = val), color = "red", size = 2, position = position_dodge(0.3)) +
  labs(title = "模型性能比较", x = "评估指标", y = "值") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

ggsave("performance_comparison.png", metrics_plot, width = 10, height = 6, dpi = 300)

# 11. 外部验证集评估 ----
if (file.exists("external_validation_data.csv")) {
  data_ext <- read.csv("external_validation_data.csv", header = TRUE)
  data_ext <- rename_with(data_ext, make.names)
  
  # 检查必要变量
  if (all(required_vars %in% colnames(data_ext))) {
    task_ext <- as_task_surv(data_ext, time = "time", event = "status", id = "External_Validation")
    ext_pred <- final_learner$predict(task_ext)
    
    ext_metrics <- map_dfr(measures, function(m) {
      data.frame(metric = m$id, value = m$score(ext_pred))
    })
    
    # 添加到性能报告
    performance_table$ext_result <- sprintf("%.3f", ext_metrics$value)
    write.csv(performance_table, "performance_summary_with_external.csv", row.names = FALSE)
    cat("\n外部验证集评估已完成\n")
  }
}

# 12. 生存曲线可视化 ----
## 12.1 代表性样本的生存曲线
set.seed(91011)
n_samples <- min(10, task_train$nrow)
sample_ids <- sample(1:task_train$nrow, n_samples)

# 获取预测生存分布
pred_distr <- final_learner$predict(task_train)$distr
times <- seq(min(data_train$time), max(data_train$time), length.out = 100)
surv_probs <- pred_distr$survival(times)

# 准备可视化数据
surv_data <- data.frame(
  time = rep(times, n_samples),
  survival = as.vector(t(surv_probs[sample_ids, ])),
  sample = factor(rep(sample_ids, each = length(times)))
)

# 绘制生存曲线
surv_plot <- ggplot(surv_data, aes(x = time, y = survival, color = sample)) +
  geom_line(alpha = 0.8) +
  labs(title = "DNNSurv预测的生存曲线", x = "时间", y = "生存概率") +
  theme_minimal() +
  theme(legend.position = "right")

ggsave("survival_curves.png", surv_plot, width = 10, height = 6, dpi = 300)

## 12.2 风险组生存曲线（按中位风险评分分组）
risk_scores <- final_learner$predict(task_train)$lp  # 获取线性预测值（风险评分）
risk_group <- ifelse(risk_scores > median(risk_scores), "高风险", "低风险")

# 实际生存曲线对比
surv_obj <- Surv(data_train$time, data_train$status)
fit <- survfit(surv_obj ~ risk_group)

risk_plot <- ggsurvplot(
  fit, data = data.frame(risk_group, time = data_train$time, status = data_train$status),
  pval = TRUE, conf.int = TRUE, legend.labs = c("低风险", "高风险"),
  xlab = "时间", ylab = "生存概率", title = "高低风险组生存曲线",
  palette = c("blue", "red")
)
ggsave("risk_group_survival.png", risk_plot, width = 10, height = 6, dpi = 300)

# 13. 模型解释（SHAP分析） ----
## 13.1 创建解释器
explainer <- explain_mlr3(
  final_learner,
  data = task_train$data(cols = task_train$feature_names),  # 仅使用特征
  y = Surv(task_train$data()$time, task_train$data()$status),
  label = "DNNSurv",
  predict_function = function(model, data) {
    predict(model, newdata = data)$lp  # 使用风险评分作为输出
  }
)

## 13.2 计算SHAP值（子样本提高效率）
set.seed(121314)
sample_data <- task_train$data(cols = task_train$feature_names) %>%
  sample_n(min(100, nrow(.)))  # 最多100个样本

shap_values <- predict_parts(
  explainer,
  new_observation = sample_data,
  type = "shap",
  B = 10  # 蒙特卡洛采样次数
)

## 13.3 SHAP可视化
shap_plot <- plot(shap_values) +
  ggtitle("特征重要性(SHAP值)") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

ggsave("shap_importance.png", shap_plot, width = 10, height = 6, dpi = 300)

# 14. 保存结果 ----
## 保存最终模型
saveRDS(final_learner, "dnnsurv_final_model.rds")

## 保存所有结果对象
save.image(file = "dnnsurv_analysis_workspace.RData")

cat("\n=== 分析完成 ===")




#Glmnet####
# 加载必要的包
library(mlr3)
library(mlr3proba)
library(mlr3tuning)
library(mlr3learners)
library(mlr3extralearners)
library(mlr3viz)
library(ggplot2)
library(survival)
library(glmnet)
library(tidyverse)  # 增强数据处理能力
library(gridExtra)  # 组合图形
library(ggpubr)     # 美化图表
library(DescTools)  # 计算置信区间

# 设置全局参数确保可复现性
set.seed(123)
options(scipen = 999)  # 避免科学计数法
theme_set(theme_pubr(base_size = 12))  # 统一图表主题

# 1. 数据准备与预处理 ----
## 1.1 数据读取与初步检查
data_path <- "C:/Users/PC/Desktop/R.csv"
if (!file.exists(data_path)) {
  stop(paste("训练数据文件不存在:", data_path))
}
data <- read.csv(data_path, header = TRUE, check.names = FALSE, stringsAsFactors = FALSE)

# 数据基本信息检查
cat("===== 训练数据基本信息 =====\n")
cat(paste("样本量:", nrow(data), "变量数:", ncol(data), "\n"))
cat("变量名:", paste(names(data), collapse = ", "), "\n")

## 1.2 变量名标准化与关键变量检查
required_vars <- c("time", "status")
if (!all(required_vars %in% names(data))) {
  stop(paste("数据缺少必要变量:", paste(setdiff(required_vars, names(data)), collapse = ", ")))
}

# 标准化变量名（移除特殊字符，确保兼容性）
data <- data %>% 
  rename_with(~make.names(.), everything()) %>% 
  rename(time = contains("time", ignore.case = TRUE),  # 确保时间变量命名正确
         status = contains("status", ignore.case = TRUE))

# 检查结局变量类型
if (!is.numeric(data$time)) stop("时间变量必须为数值型")
if (!all(data$status %in% c(0, 1))) stop("结局变量必须为0/1（0=删失，1=事件）")

## 1.3 缺失值处理（SCI研究需明确报告缺失值处理方法）
missing_summary <- data %>% 
  summarize(across(everything(), ~sum(is.na(.))/n()*100)) %>% 
  pivot_longer(everything(), names_to = "variable", values_to = "missing_pct") %>% 
  filter(missing_pct > 0)

if (nrow(missing_summary) > 0) {
  cat("\n===== 缺失值比例（%） =====\n")
  print(missing_summary, digits = 2)
  
  # 对缺失比例<5%的变量采用中位数填充，>5%的变量记录并在结果中说明
  high_missing <- filter(missing_summary, missing_pct > 5)$variable
  if (length(high_missing) > 0) {
    warning(paste("以下变量缺失比例>5%:", paste(high_missing, collapse = ", ")))
  }
  
  # 填充缺失值
  data <- data %>% 
    mutate(across(-all_of(c("time", "status")), 
                  ~ifelse(is.na(.), median(., na.rm = TRUE), .)))
}

## 1.4 异常值检测与处理
num_vars <- setdiff(names(data), c("time", "status"))
outlier_summary <- map_dfr(num_vars, function(var) {
  x <- data[[var]]
  q1 <- quantile(x, 0.25, na.rm = TRUE)
  q3 <- quantile(x, 0.75, na.rm = TRUE)
  iqr <- q3 - q1
  lower <- q1 - 1.5*iqr
  upper <- q3 + 1.5*iqr
  outlier_pct <- mean(x < lower | x > upper, na.rm = TRUE)*100
  tibble(variable = var, outlier_pct = outlier_pct)
}) %>% filter(outlier_pct > 0)

if (nrow(outlier_summary) > 0) {
  cat("\n===== 异常值比例（%） =====\n")
  print(outlier_summary, digits = 2)
}

## 1.5 创建生存任务
task_train <- as_task_surv(
  x = data,
  time = "time",
  event = "status",
  id = "Training_Set"
)

# 2. 定义学习器与调优参数 ----
## 修正原代码中的语法错误（lambda参数括号不匹配）
learner <- lrn(
  "surv.glmnet",
  # 可调参数
  alpha = to_tune(0, 1),            # 弹性网络混合参数(0=岭回归, 1=LASSO)
  lambda = to_tune(p_dbl(1e-4, 1, logscale = TRUE)),  # 正则化参数（修正括号）
  
  # 固定参数
  standardize = TRUE,               # 标准化预测变量（重要：确保系数可比性）
  maxit = 10000,                    # 增加迭代次数确保收敛
  nlambda = 100,                    # lambda值数量
  family = "cox"                    # Cox比例风险模型
)

# 3. 定义评估指标（SCI推荐报告多种互补指标）----
measures <- list(
  msr("surv.cindex", id = "cindex"),                  # 一致性指数
  msr("surv.uno_auc", times = 12, id = "auc_1yr"),    # 1年AUC
  msr("surv.uno_auc", times = 36, id = "auc_3yr"),    # 3年AUC（修正单位一致性）
  msr("surv.uno_auc", times = 60, id = "auc_5yr"),    # 5年AUC
  msr("surv.brier", times = c(12, 36, 60), id = "brier")  # Brier分数（新增：评估预测准确性）
)

# 4. 设置嵌套交叉验证与自动调优 ----
## 外层交叉验证（评估模型稳定性）
outer_resampling <- rsmp("cv", folds = 5)
## 内层交叉验证（参数调优）
inner_resampling <- rsmp("cv", folds = 5)

# 使用贝叶斯优化进行参数搜索（比网格搜索更高效）
tuner <- tnr("mbo", 
             control = tnr_control(
               seed = 123,
               verbosity = 1  # 输出调优过程
             ))

at <- auto_tuner(
  tuner = tuner,
  learner = learner,
  resampling = inner_resampling,
  measure = msr("surv.cindex"),  # 主要优化指标
  term_evals = 50,               # 评估次数（平衡计算效率与搜索完整性）
  store_models = TRUE,           # 保存中间模型用于后续分析
  store_tuning_instance = TRUE   # 保存调优过程
)

# 5. 执行嵌套交叉验证 ----
design <- benchmark_grid(
  tasks = task_train,
  learners = at,
  resamplings = outer_resampling
)

# 执行基准测试（嵌套CV）
bmr <- benchmark(design, store_models = TRUE)

# 6. 调优结果分析 ----
## 提取最佳参数
tuning_instance <- at$tuning_instance
best_params <- tuning_instance$result %>% 
  select(contains("param_")) %>% 
  rename_with(~str_remove(., "param_"), everything())

cat("\n===== 最佳参数 =====\n")
print(best_params, digits = 4)

## 可视化调优过程（SCI推荐展示参数优化轨迹）
if (requireNamespace("mlr3tuningviz", quietly = TRUE)) {
  library(mlr3tuningviz)
  g1 <- autoplot(tuning_instance, type = "surface", param_x = "alpha", param_y = "lambda") +
    ggtitle("参数空间性能分布")
  g2 <- autoplot(tuning_instance, type = "performance") +
    ggtitle("优化迭代性能轨迹")
  grid.arrange(g1, g2, ncol = 2)
  ggsave("tuning_visualization.png", width = 12, height = 5, dpi = 300)
}

# 7. 模型性能评估（带置信区间）----
## 聚合交叉验证结果
performance_metrics <- bmr$aggregate(measures)

## 计算95%置信区间（SCI要求报告）
ci_metrics <- map_dfr(measures, function(measure) {
  id <- measure$id
  scores <- bmr$score(measure)[[id]]
  ci <- DescTools::MeanCI(scores, conf.level = 0.95)
  tibble(
    metric = id,
    mean = ci[["mean"]],
    lower_ci = ci[["lwr.ci"]],
    upper_ci = ci[["upr.ci"]]
  )
})

cat("\n===== 交叉验证性能指标（95% CI） =====\n")
print(ci_metrics, digits = 3)

# 8. 训练最终模型（使用全部训练数据）----
final_learner <- lrn("surv.glmnet")
final_learner$param_set$values <- best_params
final_learner$train(task_train)

# 9. 系数与特征重要性分析 ----
## 提取最终模型系数
glmnet_model <- final_learner$model
coef_table <- coef(glmnet_model, s = best_params$lambda) %>% 
  as.matrix() %>% 
  as.data.frame() %>% 
  rename(coefficient = 1) %>% 
  filter(coefficient != 0) %>%  # 筛选非零系数
  rownames_to_column("feature") %>% 
  mutate(abs_coef = abs(coefficient)) %>% 
  arrange(desc(abs_coef))

cat("\n===== 筛选出的特征（非零系数） =====\n")
print(coef_table, digits = 3)

## 绘制系数路径图（展示正则化过程）
png("coefficient_path.png", width = 800, height = 600, res = 300)
plot(glmnet_model, xvar = "lambda", label = TRUE, col = rainbow(ncol(data)-2))
abline(v = log(best_params$lambda), lty = 2, col = "red", lwd = 2)
title("弹性网络系数路径图", line = 2.5)
mtext(paste("最佳lambda =", round(best_params$lambda, 4)), col = "red")
dev.off()

## 绘制特征重要性图（使用标准化系数）
if (nrow(coef_table) > 0) {
  p <- ggplot(coef_table, aes(x = reorder(feature, abs_coef), y = abs_coef)) +
    geom_col(fill = "steelblue", alpha = 0.8) +
    coord_flip() +
    labs(x = "特征", y = "标准化系数绝对值", 
         title = "特征重要性（基于弹性网络筛选）") +
    theme(axis.text.y = element_text(size = 10))
  ggsave("feature_importance.png", plot = p, width = 10, height = 0.5 + nrow(coef_table)*0.3, dpi = 300)
  print(p)
} else {
  warning("所有系数均为零，模型未筛选出任何特征")
}

# 10. 时间依赖性ROC分析 ----
if (requireNamespace("survivalROC", quietly = TRUE)) {
  library(survivalROC)
  
  # 获取风险分数
  pred_risk <- final_learner$predict(task_train)$score
  
  # 定义有临床意义的评估时间点（确保在数据时间范围内）
  event_times <- data$time[data$status == 1]
  valid_times <- c(12, 36, 60)  # 1,3,5年（假设时间单位为月）
  valid_times <- valid_times[valid_times <= max(event_times)]
  
  if (length(valid_times) == 0) {
    warning("所选评估时间点超出数据最大事件时间")
  } else {
    # 计算时间依赖性ROC
    roc_results <- map_dfr(valid_times, function(t) {
      roc <- survivalROC(
        Stime = data$time,
        status = data$status,
        marker = pred_risk,
        predict.time = t,
        method = "NNE",
        span = 0.25 * nrow(data)^(-0.20)  # 自适应带宽
      )
      tibble(time = t, AUC = roc$AUC, se = NA, ci_lower = NA, ci_upper = NA)
    })
    
    # 绘制时间依赖性AUC曲线
    p <- ggplot(roc_results, aes(x = time, y = AUC)) +
      geom_line(color = "blue", linewidth = 1) +
      geom_point(color = "red", size = 3) +
      geom_hline(yintercept = 0.5, linetype = "dashed", color = "gray50") +
      labs(title = "时间依赖性ROC曲线", x = "时间（月）", y = "AUC") +
      ylim(0.4, 1.0) +
      annotate("text", x = max(valid_times)*0.9, y = 0.45, 
               label = paste("1年AUC =", round(roc_results$AUC[1], 3)), 
               hjust = 1) +
      theme(plot.title = element_text(hjust = 0.5))
    ggsave("time_dependent_roc.png", plot = p, width = 8, height = 6, dpi = 300)
    print(p)
  }
} else {
  warning("请安装survivalROC包进行时间依赖性ROC分析: install.packages('survivalROC')")
}

# 11. 外部验证（若有验证集）----
validation_metrics <- NULL
data2_path <- "C:/Users/PC/Desktop/data2.csv"

if (file.exists(data2_path)) {
  data2 <- read.csv(data2_path, header = TRUE, check.names = FALSE, stringsAsFactors = FALSE)
  
  # 验证集预处理（与训练集保持一致）
  data2 <- data2 %>% 
    rename_with(~make.names(.), everything()) %>% 
    rename(time = contains("time", ignore.case = TRUE),
           status = contains("status", ignore.case = TRUE))
  
  # 确保变量一致性
  missing_vars <- setdiff(names(data), names(data2))
  if (length(missing_vars) > 0) {
    stop(paste("验证集缺少训练集变量:", paste(missing_vars, collapse = ", ")))
  }
  extra_vars <- setdiff(names(data2), names(data))
  if (length(extra_vars) > 0) {
    data2 <- data2 %>% select(-all_of(extra_vars))  # 移除训练集没有的变量
  }
  
  # 填充验证集缺失值（使用训练集的中位数）
  for (var in num_vars) {
    if (any(is.na(data2[[var]]))) {
      train_median <- median(data[[var]], na.rm = TRUE)
      data2[[var]] <- ifelse(is.na(data2[[var]]), train_median, data2[[var]])
    }
  }
  
  # 创建验证集任务
  task_test <- as_task_surv(
    x = data2,
    time = "time",
    event = "status",
    id = "Validation_Set"
  )
  
  # 在验证集上评估
  pred_test <- final_learner$predict(task_test)
  validation_metrics <- map_dfr(measures, function(measure) {
    tibble(
      metric = measure$id,
      value = measure$score(pred_test)
    )
  })
  
  cat("\n===== 验证集性能指标 =====\n")
  print(validation_metrics, digits = 3)
} else {
  warning(paste("验证集文件不存在:", data2_path))
}

# 12. 模型解释（部分依赖图）----
if (requireNamespace("iml", quietly = TRUE) && nrow(coef_table) >= 1) {
  library(iml)
  
  # 准备解释数据（排除结局变量）
  explainer_data <- data %>% select(-time, -status)
  
  # 创建预测函数（返回风险分数）
  pred_fun <- function(model, newdata) {
    newdata_task <- as_task_surv(x = cbind(newdata, data[, c("time", "status")]),
                                 time = "time", event = "status")
    predict(model, newdata_task)$score
  }
  
  # 创建解释器
  predictor <- Predictor$new(
    model = final_learner,
    data = explainer_data,
    predict.fun = pred_fun,
    y = Surv(data$time, data$status)
  )
  
  # 对最重要的2-3个特征绘制部分依赖图
  top_features <- head(coef_table$feature, min(3, nrow(coef_table)))
  pdp_plots <- map(top_features, function(feature) {
    fe <- FeatureEffect$new(predictor, feature = feature, method = "pdp")
    plot(fe) + 
      labs(title = paste("部分依赖图:", feature),
           x = feature, y = "预测风险分数") +
      theme_minimal()
  })
  
  grid.arrange(grobs = pdp_plots, ncol = 1)
  ggsave("partial_dependence_plots.png", width = 8, height = 6*length(top_features), dpi = 300)
}

# 13. 结果保存（确保可复现性）----
## 创建结果目录
if (!dir.exists("results")) dir.create("results")

## 保存最终模型
saveRDS(final_learner, "results/final_glmnet_model.rds")

## 保存性能指标（含置信区间）
write.csv(ci_metrics, "results/cv_performance_with_ci.csv", row.names = FALSE)

## 保存验证集结果
if (!is.null(validation_metrics)) {
  write.csv(validation_metrics, "results/validation_performance.csv", row.names = FALSE)
}

## 保存特征系数
write.csv(coef_table, "results/feature_coefficients.csv", row.names = FALSE)

## 保存调优结果
saveRDS(tuning_instance, "results/tuning_instance.rds")

cat("\n===== 分析完成，结果已保存至'results'目录 =====\n")


#GBM####
rm(list = ls())
library(survival)
library(gbm)
library(timeROC)
library(caret)
library(dplyr)
library(ggplot2)

# 设置随机种子保证结果可重复
set.seed(125)

#1 数据加载与预处理----
data <- read.csv("C:/Users/PC/Desktop/R.csv", header = TRUE)

# 检查数据是否有缺失值
if (any(is.na(data))) {
  warning("数据包含缺失值，需要进行处理")
  # 简单处理：删除包含缺失值的行
  data <- na.omit(data)
}

#2 划分训练集、测试集和验证集----
train_index <- createDataPartition(data$status, p = 0.6, list = FALSE)
train_df <- data[train_index, ]
remaining <- data[-train_index, ]
test_index <- createDataPartition(remaining$status, p = 0.5, list = FALSE)
test_df <- remaining[test_index, ]
valid_df <- remaining[-test_index, ]  # 验证集(data2)

#3 定义参数网格进行优化----
param_grid <- expand.grid(
  n.trees = c(1000, 2000, 3000),
  shrinkage = c(0.001, 0.005, 0.01),
  interaction.depth = c(2, 3, 4),
  n.minobsinnode = c(5, 10, 15)
)

# 交叉验证设置
cv_ctrl <- trainControl(
  method = "cv",
  number = 5,
  classProbs = FALSE,
  summaryFunction = function(data, lev = NULL, model = NULL) {
    # 自定义评估函数，使用C-index
    concordance.index <- survival::concordance(Surv(data$obs, data$status) ~ data$pred)
    out <- c(concordance.index$concordance)
    names(out) <- c("Cindex")
    out
  }
)

#4 最佳模型初始化----
best_model <- NULL
best_cindex <- 0
best_params <- NULL

# 参数优化过程
for (i in 1:nrow(param_grid)) {
  current_params <- param_grid[i, ]
  
  cat(sprintf("Testing parameters: n.trees=%d, shrinkage=%.3f, interaction.depth=%d, n.minobsinnode=%d\n",
              current_params$n.trees, current_params$shrinkage, 
              current_params$interaction.depth, current_params$n.minobsinnode))
  
  # 训练模型
  model <- gbm(
    Surv(time, status) ~ .,
    distribution = "coxph",
    data = train_df,
    n.trees = current_params$n.trees,
    shrinkage = current_params$shrinkage,
    interaction.depth = current_params$interaction.depth,
    n.minobsinnode = current_params$n.minobsinnode,
    cv.folds = 5,
    verbose = FALSE
  )
  
  # 获取最佳树数量
  best_iter <- gbm.perf(model, plot.it = FALSE, method = "cv")
  
  # 预测并计算C-index
  pred_train <- predict(model, train_df, n.trees = best_iter)
  cindex <- survConcordance(Surv(train_df$time, train_df$status) ~ pred_train)$concordance
  
  # 更新最佳模型
  if (cindex > best_cindex) {
    best_cindex <- cindex
    best_model <- model
    best_params <- current_params
    best_params$best_iter <- best_iter
  }
}

# 输出最佳参数
cat("\nBest parameters found:\n")
print(best_params)

#5使用最佳参数重新训练模型----
final_model <- gbm(
  Surv(time, status) ~ .,
  distribution = "coxph",
  data = train_df,
  n.trees = best_params$n.trees,
  shrinkage = best_params$shrinkage,
  interaction.depth = best_params$interaction.depth,
  n.minobsinnode = best_params$n.minobsinnode,
  cv.folds = 5,
  verbose = FALSE
)

#确定最佳树数量
best_iter_final <- gbm.perf(final_model, plot.it = TRUE, method = "cv")

#在所有数据集上预测
pred_train <- predict(final_model, train_df, n.trees = best_iter_final)
pred_test <- predict(final_model, test_df, n.trees = best_iter_final)
pred_valid <- predict(final_model, valid_df, n.trees = best_iter_final)

#创建包含预测结果的数据框
GBMtrain_data <- data.frame(train_df, riskscore = pred_train)
GBMtest_data <- data.frame(test_df, riskscore = pred_test)
GBMvalid_data <- data.frame(valid_df, riskscore = pred_valid)

#6定义评估函数----
evaluate_model <- function(data, title) {
  # 计算时间依赖性ROC
  ROC <- timeROC(
    T = data$time,
    delta = data$status,
    marker = data$riskscore,
    cause = 1,
    weighting = "marginal",
    times = c(12, 36, 60),
    iid = TRUE
  )
  
  # 打印AUC结果
  cat("\n", title, " AUC results:\n")
  cat("1-year AUC:", round(ROC$AUC[1], 3), "\n")
  cat("3-year AUC:", round(ROC$AUC[2], 3), "\n")
  cat("5-year AUC:", round(ROC$AUC[3], 3), "\n")
  
  # 绘制ROC曲线
  plot(ROC, time = 12, col = "red", lwd = 3, title = title)
  plot(ROC, time = 36, col = "blue", add = TRUE, lwd = 3)
  plot(ROC, time = 60, col = "green", add = TRUE, lwd = 3)
  legend("bottomright",
         c(paste0("AUC at 1 year: ", round(ROC$AUC[1], 3)),
           paste0("AUC at 3 year: ", round(ROC$AUC[2], 3)),
           paste0("AUC at 5 year: ", round(ROC$AUC[3], 3))),
         col = c("red", "blue", "green"), lty = 1, lwd = 3, bty = "n", cex = 1.2)
  
  return(ROC)
}

# 7评估训练集----
train_roc <- evaluate_model(GBMtrain_data, "Training Set")

# 评估测试集
test_roc <- evaluate_model(GBMtest_data, "Test Set")

# 评估验证集(data2)
valid_roc <- evaluate_model(GBMvalid_data, "Validation Set")

# 8特征重要性分析----
rfs1 <- summary(final_model, plotit = FALSE)
top_features <- rfs1 %>% 
  arrange(desc(rel.inf)) %>% 
  head(10)

# 9绘制特征重要性图----
ggplot(top_features, aes(x = reorder(var, rel.inf), y = rel.inf, fill = var)) +
  geom_col() +
  coord_flip() +
  theme_bw() +
  labs(x = "Features", y = "Relative Influence", title = "Top 10 Features in GBM Model") +
  theme(legend.position = "none")

# 10保存结果----
write.csv(GBMtrain_data, "GBMtrain_data.csv")
write.csv(GBMtest_data, "GBMtest_data.csv")
write.csv(GBMvalid_data, "GBMvalid_data.csv")
write.csv(top_features, "GBM_top_features.csv")

# 模型性能汇总
performance_summary <- data.frame(
  Dataset = c("Training", "Test", "Validation"),
  AUC_1year = c(train_roc$AUC[1], test_roc$AUC[1], valid_roc$AUC[1]),
  AUC_3year = c(train_roc$AUC[2], test_roc$AUC[2], valid_roc$AUC[2]),
  AUC_5year = c(train_roc$AUC[3], test_roc$AUC[3], valid_roc$AUC[3])
)

print(performance_summary)



#RSF####
rm(list = ls())
library(randomForestSRC)
library(survival)
library(timeROC)
library(ggplot2)
library(caret)
library(pROC)
library(ggRandomForests)

# 设置随机种子保证结果可重复
set.seed(124)

# 1数据加载与预处理----
data <- read.csv("C:/Users/PC/Desktop/R.csv", header = TRUE)
data2 <- read.csv("C:/Users/PC/Desktop/validation_data.csv", header = TRUE, row.names = 1) # 假设有验证集

# 检查数据完整性
check_missing <- function(df) {
  sapply(df, function(x) sum(is.na(x)))
}
print("训练集缺失值检查:")
print(check_missing(data))
print("验证集缺失值检查:")
print(check_missing(data2))

# 数据分割 - 使用分层抽样保证事件比例一致
create_stratified_split <- function(data, ratio = 0.7) {
  event_indices <- which(data$status == 1)
  nonevent_indices <- which(data$status == 0)
  
  train_event <- sample(event_indices, size = round(length(event_indices) * ratio))
  train_nonevent <- sample(nonevent_indices, size = round(length(nonevent_indices) * ratio))
  
  train_indices <- c(train_event, train_nonevent)
  test_indices <- setdiff(1:nrow(data), train_indices)
  
  list(train = data[train_indices, ], test = data[test_indices, ])
}

split_data <- create_stratified_split(data, ratio = 0.7)
train_df <- split_data$train
test_df <- split_data$test

# 2参数优化函数----
tune_rsf <- function(train_data, ntree_grid = c(500, 1000, 1500),
                     mtry_grid = c(sqrt(ncol(train_data)-2), (ncol(train_data)-2)/2, (ncol(train_data)-2)/3),
                     nodesize_grid = c(3, 5, 10)) {
  
  best_auc <- 0
  best_params <- list()
  results <- data.frame()
  
  for(ntree in ntree_grid) {
    for(mtry in mtry_grid) {
      for(nodesize in nodesize_grid) {
        cat("Testing ntree:", ntree, "mtry:", mtry, "nodesize:", nodesize, "\n")
        
        # 使用交叉验证评估参数
        cv_folds <- 5
        cv_auc <- numeric(cv_folds)
        
        for(i in 1:cv_folds) {
          cv_indices <- sample(1:nrow(train_data), size = round(nrow(train_data)*0.8))
          cv_train <- train_data[cv_indices, ]
          cv_test <- train_data[-cv_indices, ]
          
          model <- rfsrc(Surv(time, status) ~ ., cv_train,
                         ntree = ntree,
                         mtry = mtry,
                         nodesize = nodesize,
                         splitrule = "logrank",
                         importance = TRUE,
                         seed = 123)
          
          pred <- predict(model, newdata = cv_test)$predicted
          roc <- timeROC(T = cv_test$time,
                         delta = cv_test$status,
                         marker = pred,
                         cause = 1,
                         times = c(12, 36, 60),
                         iid = TRUE)
          
          cv_auc[i] <- mean(roc$AUC)
        }
        
        mean_auc <- mean(cv_auc)
        results <- rbind(results, data.frame(ntree = ntree, 
                                             mtry = mtry, 
                                             nodesize = nodesize, 
                                             auc = mean_auc))
        
        if(mean_auc > best_auc) {
          best_auc <- mean_auc
          best_params <- list(ntree = ntree, 
                              mtry = mtry, 
                              nodesize = nodesize)
        }
      }
    }
  }
  
  return(list(best_params = best_params, results = results))
}

# 3执行参数优化----
tune_results <- tune_rsf(train_df)
best_params <- tune_results$best_params
print("最佳参数组合:")
print(best_params)

# 4使用最佳参数训练最终模型----
final_model <- rfsrc(Surv(time, status) ~ ., train_df,
                     ntree = best_params$ntree,
                     mtry = best_params$mtry,
                     nodesize = best_params$nodesize,
                     splitrule = "logrank",
                     importance = TRUE,
                     seed = 123)

# 5模型评估函数----
evaluate_model <- function(model, data, data_name = "Dataset") {
  pred <- predict(model, newdata = data)$predicted
  
  # 计算风险组
  risk_cutoff <- median(pred)
  risk_group <- ifelse(pred > risk_cutoff, "high_risk", "low_risk")
  
  # 生存曲线比较
  surv_diff <- survdiff(Surv(time, status) ~ risk_group, data = data)
  p_value <- 1 - pchisq(surv_diff$chisq, length(surv_diff$n) - 1)
  
  # 时间依赖性ROC
  roc <- timeROC(T = data$time,
                 delta = data$status,
                 marker = pred,
                 cause = 1,
                 times = c(12, 36, 60),
                 iid = TRUE)
  
  # 绘制ROC曲线
  plot(roc, time = 12, col = "red", lwd = 2, title = paste(data_name, "ROC"))
  plot(roc, time = 36, col = "blue", add = TRUE, lwd = 2)
  plot(roc, time = 60, col = "green", add = TRUE, lwd = 2)
  legend("bottomright",
         c(paste0("1-year AUC: ", round(roc$AUC[1], 3)),
           paste0("3-year AUC: ", round(roc$AUC[2], 3)),
           paste0("5-year AUC: ", round(roc$AUC[3], 3))),
         col = c("red", "blue", "green"), lty = 1, lwd = 2)
  
  # 返回评估结果
  list(roc = roc,
       risk_cutoff = risk_cutoff,
       p_value = p_value,
       risk_group = risk_group)
}

# 6在训练集上评估----
print("训练集评估结果:")
train_eval <- evaluate_model(final_model, train_df, "Training Set")

# 在测试集上评估
print("测试集评估结果:")
test_eval <- evaluate_model(final_model, test_df, "Test Set")

# 在外部验证集上评估
print("外部验证集评估结果:")
valid_eval <- evaluate_model(final_model, data2, "Validation Set")

# 7变量重要性分析----
var_importance <- final_model$importance
var_importance_df <- data.frame(variable = names(var_importance),
                                importance = var_importance)
var_importance_df <- var_importance_df[order(-var_importance_df$importance), ]

# 8可视化前20个重要变量----
ggplot(head(var_importance_df, 20), aes(x = reorder(variable, importance), y = importance)) +
  geom_col(fill = "steelblue") +
  coord_flip() +
  labs(x = "Variable", y = "Importance", title = "Top 20 Important Variables") +
  theme_minimal()

# 9保存重要变量----
write.csv(var_importance_df, "variable_importance.csv", row.names = FALSE)

# 模型性能汇总
performance_summary <- data.frame(
  Dataset = c("Training", "Test", "Validation"),
  AUC_1year = c(train_eval$roc$AUC[1], test_eval$roc$AUC[1], valid_eval$roc$AUC[1]),
  AUC_3year = c(train_eval$roc$AUC[2], test_eval$roc$AUC[2], valid_eval$roc$AUC[2]),
  AUC_5year = c(train_eval$roc$AUC[3], test_eval$roc$AUC[3], valid_eval$roc$AUC[3]),
  P_value = c(train_eval$p_value, test_eval$p_value, valid_eval$p_value)
)

print("模型性能汇总:")
print(performance_summary)

# 保存模型
saveRDS(final_model, "final_rsf_model.rds")



#SVM####
rm(list = ls())
library(survival)
library(survivalsvm)
library(timeROC)
library(caret)
library(ggplot2)
library(pROC)

set.seed(123)
# 1数据加载----
data <- read.csv("C:/Users/PC/Desktop/R.csv", header = TRUE)
data2 <- read.csv("C:/Users/PC/Desktop/data2.csv", header = TRUE) # 假设验证集路径

# 数据分割
index <- sample(1:nrow(data), nrow(data)*0.8, replace = FALSE)
train_df <- data[index, ]
test_df <- data[-index, ]

# 2定义评估函数----
evaluate_model <- function(model, data, times = c(12, 36, 60)) {
  riskscore <- predict(model, data, type = "risk")
  riskscore1 <- riskscore[["predicted"]]
  riskscore2 <- riskscore1[1, ]
  pred_data <- data.frame(data, riskscore = -riskscore2)
  
  ROC <- timeROC(T = pred_data$time,   
                 delta = pred_data$status,   
                 marker = pred_data$riskscore,
                 cause = 1,           
                 weighting = "marginal",   
                 times = times,       
                 iid = TRUE)
  
  return(list(AUC = ROC$AUC, ROC = ROC, pred_data = pred_data))
}

# 3参数网格搜索----
tune_survsvm <- function(train_df, type, kernel, gamma.mu_range = c(0.01, 0.1, 1, 10),
                         diff.meth = "makediff1", n_folds = 5) {
  
  # 创建交叉验证折叠
  folds <- createFolds(1:nrow(train_df), k = n_folds)
  
  best_auc <- 0
  best_params <- list()
  all_results <- data.frame()
  
  for (gamma in gamma.mu_range) {
    for (mu in gamma.mu_range) {
      fold_aucs <- numeric(n_folds)
      
      for (i in 1:n_folds) {
        train_index <- unlist(folds[-i])
        valid_index <- folds[[i]]
        
        model <- tryCatch({
          survivalsvm(Surv(time, status) ~ ., 
                      gamma.mu = c(gamma, mu),
                      subset = train_index, 
                      data = train_df,
                      opt.meth = "quadprog",
                      type = type,
                      kernel = kernel,
                      diff.meth = diff.meth)
        }, error = function(e) NULL)
        
        if (!is.null(model)) {
          eval <- evaluate_model(model, train_df[valid_index, ])
          fold_aucs[i] <- mean(eval$AUC)
        }
      }
      
      mean_auc <- mean(fold_aucs)
      
      if (mean_auc > best_auc) {
        best_auc <- mean_auc
        best_params <- list(gamma = gamma, mu = mu)
      }
      
      all_results <- rbind(all_results, 
                           data.frame(type = type, kernel = kernel, 
                                      gamma = gamma, mu = mu,
                                      AUC = mean_auc))
    }
  }
  
  return(list(best_params = best_params, best_auc = best_auc, all_results = all_results))
}

# 定义要比较的模型类型和核函数
model_types <- c("regression", "vanbelle1", "hybrid")
kernels <- c("lin_kernel", "add_kernel", "rbf_kernel")

# 4并行化参数搜索----
library(doParallel)
cl <- makeCluster(detectCores() - 1)
registerDoParallel(cl)

# 执行参数搜索
tuning_results <- foreach(type = model_types, .combine = rbind) %:%
  foreach(kernel = kernels, .combine = rbind) %dopar% {
    result <- tune_survsvm(train_df, type = type, kernel = kernel)
    data.frame(type = type, kernel = kernel, 
               gamma = result$best_params$gamma,
               mu = result$best_params$mu,
               AUC = result$best_auc)
  }

stopCluster(cl)

# 选择最佳模型
best_model_info <- tuning_results[which.max(tuning_results$AUC), ]

# 训练最佳模型
best_model <- survivalsvm(Surv(time, status) ~ ., 
                          gamma.mu = c(best_model_info$gamma, best_model_info$mu),
                          data = train_df,
                          opt.meth = "quadprog",
                          type = best_model_info$type,
                          kernel = best_model_info$kernel,
                          diff.meth = "makediff1")

# 8评估最佳模型----
train_eval <- evaluate_model(best_model, train_df)
test_eval <- evaluate_model(best_model, test_df)
data2_eval <- evaluate_model(best_model, data2)

# 9结果可视化----
plot_roc <- function(roc_result, dataset_name) {
  df <- data.frame(
    Time = rep(c("1 year", "3 year", "5 year"), each = length(roc_result$ROC$TP[,1])),
    TP = c(roc_result$ROC$TP[,1], roc_result$ROC$TP[,2], roc_result$ROC$TP[,3]),
    FP = c(roc_result$ROC$FP[,1], roc_result$ROC$FP[,2], roc_result$ROC$FP[,3])
  )
  
  auc_values <- c(
    paste0("1 year: ", round(roc_result$AUC[1], 3)),
    paste0("3 year: ", round(roc_result$AUC[2], 3)),
    paste0("5 year: ", round(roc_result$AUC[3], 3))
  )
  
  ggplot(df, aes(x = FP, y = TP, color = Time)) +
    geom_line(size = 1) +
    geom_abline(intercept = 0, slope = 1, linetype = "dashed") +
    labs(title = paste("ROC Curves -", dataset_name),
         x = "False Positive Rate",
         y = "True Positive Rate",
         color = "Time (AUC)") +
    scale_color_manual(values = c("red", "blue", "green"),
                       labels = paste(levels(df$Time), auc_values)) +
    theme_minimal() +
    theme(legend.position = "bottom")
}

# 绘制ROC曲线
plot_roc(train_eval, "Training Set")
plot_roc(test_eval, "Test Set")
plot_roc(data2_eval, "Validation Set (data2)")

# 输出结果
cat("Best Model Parameters:\n")
print(best_model_info)

cat("\nTraining Set AUC:\n")
print(train_eval$AUC)

cat("\nTest Set AUC:\n")
print(test_eval$AUC)

cat("\nValidation Set (data2) AUC:\n")
print(data2_eval$AUC)

# 10保存结果----
write.csv(train_eval$pred_data, "SVM_train_results.csv")
write.csv(test_eval$pred_data, "SVM_test_results.csv")
write.csv(data2_eval$pred_data, "SVM_data2_results.csv")

# 模型比较结果
write.csv(tuning_results, "SVM_model_comparison.csv")





#XGboost####
rm(list = ls())
set.seed(124)

# 加载必要的库
library(xgboost)
library(survival)
library(timeROC)
library(caret)
library(shapviz)
library(ggplot2)

# 1数据准备----
data <- read.csv("C:/Users/PC/Desktop/R.csv", header = TRUE)
credit_df <- data

# 分割数据集 (50%训练，50%验证)
index <- sample(1:nrow(credit_df), nrow(credit_df)*0.5, replace = FALSE)
data <- credit_df[index, ]
data2 <- credit_df[-index, ]

# 准备训练数据
label <- ifelse(data$status == 1, data$time, -data$time)
x_train <- as.matrix(data[, c(3:ncol(data))])
x_label <- label
dtrain <- xgb.DMatrix(x_train, label = x_label)

# 准备验证数据
label2 <- ifelse(data2$status == 1, data2$time, -data2$time)
x_test <- as.matrix(data2[, c(3:ncol(data2))])
x_label2 <- label2
dtest <- xgb.DMatrix(x_test, label = x_label2)

# 2定义参数搜索网格----
param_grid <- expand.grid(
  eta = c(0.01, 0.05, 0.1, 0.3),
  max_depth = c(3, 5, 7),
  subsample = c(0.6, 0.8, 1),
  colsample_bytree = c(0.6, 0.8, 1),
  alpha = c(0, 0.1, 0.5),
  lambda = c(0, 0.1, 1)
)

# 交叉验证函数
xgb_cv_survival <- function(params, data, nrounds = 100, nfold = 5) {
  cv_model <- xgb.cv(
    params = c(
      list(
        objective = "survival:cox",
        eval_metric = "cox-nloglik"
      ),
      params
    ),
    data = data,
    nrounds = nrounds,
    nfold = nfold,
    early_stopping_rounds = 10,
    verbose = 0
  )
  
  best_iter <- cv_model$best_iteration
  min_score <- min(cv_model$evaluation_log$test_cox_nloglik_mean)
  
  return(list(score = min_score, iter = best_iter))
}

# 3参数优化----
best_score <- Inf
best_params <- NULL
best_iter <- 0

# 随机搜索50组参数组合
for (i in 1:50) {
  current_params <- as.list(param_grid[sample(nrow(param_grid), 1), ])
  
  cat("Testing parameters: ", toString(current_params), "\n")
  
  result <- tryCatch({
    xgb_cv_survival(current_params, dtrain)
  }, error = function(e) {
    return(list(score = Inf, iter = 0))
  })
  
  if (result$score < best_score) {
    best_score <- result$score
    best_params <- current_params
    best_iter <- result$iter
    cat("New best score: ", best_score, " at iteration ", best_iter, "\n")
  }
}

# 4使用最佳参数训练最终模型----
final_params <- c(
  list(
    objective = "survival:cox",
    eval_metric = "cox-nloglik"
  ),
  best_params
)

xgb_model <- xgb.train(
  params = final_params,
  data = dtrain,
  nrounds = best_iter,
  watchlist = list(train = dtrain, test = dtest),
  early_stopping_rounds = 10,
  verbose = 1
)

# 5训练集评估----
train_pred <- predict(xgb_model, dtrain)
train_data <- data.frame(data, riskscore = train_pred)
train_roc <- timeROC(
  T = train_data$time,
  delta = train_data$status,
  marker = train_data$riskscore,
  cause = 1,
  weighting = "marginal",
  times = c(12, 36, 60),
  iid = TRUE
)

# 6验证集评估----
test_pred <- predict(xgb_model, dtest)
test_data <- data.frame(data2, riskscore = test_pred)
test_roc <- timeROC(
  T = test_data$time,
  delta = test_data$status,
  marker = test_data$riskscore,
  cause = 1,
  weighting = "marginal",
  times = c(12, 36, 60),
  iid = TRUE
)

# 7绘制训练集ROC曲线----
plot(train_roc, time = 12, col = "red", lwd = 3, title = "Training Set ROC")
plot(train_roc, time = 36, col = "blue", add = TRUE, lwd = 3)
plot(train_roc, time = 60, col = "green", add = TRUE, lwd = 3)
legend("bottomright",
       c(paste0("AUC at 1 year: ", round(train_roc$AUC[1], 3)),
         paste0("AUC at 3 year: ", round(train_roc$AUC[2], 3)),
         paste0("AUC at 5 year: ", round(train_roc$AUC[3], 3))),
       col = c("red", "blue", "green"), lty = 1, lwd = 3, bty = "n", cex = 1.2)

# 绘制验证集ROC曲线
plot(test_roc, time = 12, col = "red", lwd = 3, title = "Validation Set ROC")
plot(test_roc, time = 36, col = "blue", add = TRUE, lwd = 3)
plot(test_roc, time = 60, col = "green", add = TRUE, lwd = 3)
legend("bottomright",
       c(paste0("AUC at 1 year: ", round(test_roc$AUC[1], 3)),
         paste0("AUC at 3 year: ", round(test_roc$AUC[2], 3)),
         paste0("AUC at 5 year: ", round(test_roc$AUC[3], 3))),
       col = c("red", "blue", "green"), lty = 1, lwd = 3, bty = "n", cex = 1.2)

# 输出模型性能
cat("Training Set Performance:\n")
cat("1-year AUC:", round(train_roc$AUC[1], 3), "\n")
cat("3-year AUC:", round(train_roc$AUC[2], 3), "\n")
cat("5-year AUC:", round(train_roc$AUC[3], 3), "\n\n")

cat("Validation Set Performance:\n")
cat("1-year AUC:", round(test_roc$AUC[1], 3), "\n")
cat("3-year AUC:", round(test_roc$AUC[2], 3), "\n")
cat("5-year AUC:", round(test_roc$AUC[3], 3), "\n")

# 8SHAP分析----
X_small <- x_train[sample(nrow(x_train), min(50, nrow(x_train))), ]
shp <- shapviz(xgb_model, X_pred = data.matrix(X_small), X = X_small)

# 特征重要性图
sv_importance(shp, kind = "bar") + 
  theme_bw() +
  ggtitle("Feature Importance (SHAP values)")

sv_importance(shp, kind = "beeswarm") + 
  theme_bw() +
  ggtitle("Beeswarm Plot of SHAP values")











