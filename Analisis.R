library(forecast)
library(TSA)
library(lmtest)
library(rugarch)
library(FinTS)
library(fGarch)
library(tseries)

# Import Data
data_myor <- read.csv("Dataset - Harga Saham Mayora.csv", header = TRUE, check.names = FALSE)
names(data_myor)[1] <- "Date"
data_myor <- data_myor[nrow(data_myor):1, ]

data_myor$Price <- as.numeric(gsub(",", "", data_myor$Price))
data_myor$Open  <- as.numeric(gsub(",", "", data_myor$Open))
data_myor$High  <- as.numeric(gsub(",", "", data_myor$High))
data_myor$Low   <- as.numeric(gsub(",", "", data_myor$Low))

head(data_myor)
summary(data_myor[, c("Price", "Open", "High", "Low")])
sd(data_myor$Price)

D.MYOR <- ts(data_myor$Price)
plot.ts(D.MYOR, main = "Harga Saham MYOR (2024 - 2026)", ylab = "Price")

## uji stasioner
adf.test(D.MYOR)

## differencing
d1 <- diff(D.MYOR, differences = 1)
plot.ts(d1)
adf.test(d1)

## identifikasi model
acf(d1, lag.max = 20)
pacf(d1, lag.max = 20)
eacf(d1, ar.max = 7, ma.max = 7)

## split data 80:20
n <- length(D.MYOR)
n.train <- floor(0.8 * n)
train <- D.MYOR[1:n.train]
test  <- D.MYOR[(n.train + 1):n]

## model alternatif
m1 <- Arima(train, order = c(0,1,0), method = "ML")
m2 <- Arima(train, order = c(1,1,0), method = "ML")
m3 <- Arima(train, order = c(0,1,1), method = "ML")
m4 <- Arima(train, order = c(1,1,1), method = "ML")
m5 <- Arima(train, order = c(2,1,1), method = "ML")
m6 <- Arima(train, order = c(1,1,2), method = "ML")

n.aic <- cbind(m1$aic, m2$aic, m3$aic, m4$aic, m5$aic, m6$aic)
n.aic

coeftest(m3)
coeftest(m4)
coeftest(m5)

## diagnosis model
er <- residuals(m4)
shapiro.test(er)
qqnorm(er)
qqline(er)
Box.test(er, type = "Ljung-Box")

## evaluasi akurasi dan peramalan
f_test <- forecast(m4, h = length(test))
accuracy_arima <- accuracy(f_test, test)
accuracy_arima

m_full <- Arima(D.MYOR, order = c(1,1,1), method = "ML")
f1 <- forecast(m_full, h = 14)
f1
plot(f1)

# Menghitung Return
RT <- diff(D.MYOR) / head(D.MYOR, -1)
plot.ts(RT, main = "Return Saham MYOR", ylab = "Return")

# Uji Stasioneritas Return
adf.test(RT)
acf(RT, lag.max = 10)
pacf(RT, lag.max = 10)
eacf(RT, ar.max = 7, ma.max = 7)

# Pemodelan Mean (ARMA)
MRt1 <- arima(RT, order = c(0,0,1), method = "ML")
MRt2 <- arima(RT, order = c(1,0,0), method = "ML")
MRt3 <- arima(RT, order = c(1,0,1), method = "ML")
MRt4 <- arima(RT, order = c(2,0,0), method = "ML")
MRt5 <- arima(RT, order = c(2,0,1), method = "ML")
MRt6 <- arima(RT, order = c(2,0,2), method = "ML")

vaic <- cbind(
  MRt1 = MRt1$aic, MRt2 = MRt2$aic, MRt3 = MRt3$aic,
  MRt4 = MRt4$aic, MRt5 = MRt5$aic, MRt6 = MRt6$aic
)
vaic

coeftest(MRt1)
coeftest(MRt2)
coeftest(MRt3)
coeftest(MRt4)
coeftest(MRt6)

# Diagnosis Model Mean
err <- MRt3$residuals
shapiro.test(err)
qqnorm(err)
qqline(err)
Box.test(err, type = "Ljung-Box")

# Uji heteroskedastisitas (ARCH test) - Uji LM (Lagrange Multiplier)
for(i in 1:20)
{
  AT <- ArchTest(err, lag = i, demean = TRUE)
  cat("P value LM test lag ke", i, "adalah", AT$p.value, "\n")
}

# Pemodelan ARCH/GARCH pada Return MYOR (RT)
arc1 <- ugarchspec(variance.model = list(model = "sGARCH", garchOrder = c(1,0)),
                   mean.model = list(armaOrder = c(1,1)))
arc1fit <- ugarchfit(spec = arc1, data = RT)
infocriteria(arc1fit)

arc2 <- ugarchspec(variance.model = list(model = "sGARCH", garchOrder = c(2,0)),
                   mean.model = list(armaOrder = c(1,1)))
arc2fit <- ugarchfit(spec = arc2, data = RT)
infocriteria(arc2fit)

arc3 <- ugarchspec(variance.model = list(model = "sGARCH", garchOrder = c(1,1)),
                   mean.model = list(armaOrder = c(1,1)))
arc3fit <- ugarchfit(spec = arc3, data = RT)
infocriteria(arc3fit)

arc4 <- ugarchspec(variance.model = list(model = "sGARCH", garchOrder = c(1,2)),
                   mean.model = list(armaOrder = c(1,1)))
arc4fit <- ugarchfit(spec = arc4, data = RT)
infocriteria(arc4fit)

# Peramalan Full Data
ramalMYOR <- ugarchforecast(arc3fit, data = RT, n.ahead = 10, n.roll = 0)
ramalMYOR
plot(ramalMYOR, which = 1)
plot(ramalMYOR, which = 3)

# Split Data 80:20 dan Evaluasi Akurasi (RMSE dan MAPE)
nr <- length(RT)
n.tr <- floor(0.8 * nr)
n.te <- nr - n.tr
test_rt <- RT[(n.tr + 1):nr]

fit_s1 <- ugarchfit(spec = arc1, data = RT, out.sample = n.te)
fit_s2 <- ugarchfit(spec = arc2, data = RT, out.sample = n.te)
fit_s3 <- ugarchfit(spec = arc3, data = RT, out.sample = n.te)
fit_s4 <- ugarchfit(spec = arc4, data = RT, out.sample = n.te)

ramal_s1 <- ugarchforecast(fit_s1, n.ahead = 1, n.roll = n.te - 1)
ramal_s2 <- ugarchforecast(fit_s2, n.ahead = 1, n.roll = n.te - 1)
ramal_s3 <- ugarchforecast(fit_s3, n.ahead = 1, n.roll = n.te - 1)
ramal_s4 <- ugarchforecast(fit_s4, n.ahead = 1, n.roll = n.te - 1)

pred1 <- as.numeric(fitted(ramal_s1))
pred2 <- as.numeric(fitted(ramal_s2))
pred3 <- as.numeric(fitted(ramal_s3))
pred4 <- as.numeric(fitted(ramal_s4))

idx_nz <- test_rt != 0
eval_arch <- rbind(
  ARCH_10  = c(RMSE = sqrt(mean((test_rt - pred1)^2)), MAPE = mean(abs((test_rt[idx_nz] - pred1[idx_nz]) / test_rt[idx_nz])) * 100),
  ARCH_20  = c(RMSE = sqrt(mean((test_rt - pred2)^2)), MAPE = mean(abs((test_rt[idx_nz] - pred2[idx_nz]) / test_rt[idx_nz])) * 100),
  GARCH_11 = c(RMSE = sqrt(mean((test_rt - pred3)^2)), MAPE = mean(abs((test_rt[idx_nz] - pred3[idx_nz]) / test_rt[idx_nz])) * 100),
  GARCH_12 = c(RMSE = sqrt(mean((test_rt - pred4)^2)), MAPE = mean(abs((test_rt[idx_nz] - pred4[idx_nz]) / test_rt[idx_nz])) * 100)
)
eval_arch

# Ekspor hasil analisis untuk dashboard
data_myor$Date <- as.Date(data_myor$Date, format = "%m/%d/%Y")
data_myor$Change_Pct <- as.numeric(gsub("%", "", data_myor$`Change %`))
data_myor$Volume_Label <- as.character(data_myor$`Vol.`)
data_myor$Daily_Return <- c(NA, diff(data_myor$Price) / head(data_myor$Price, -1))
data_myor$Daily_Return_Pct <- data_myor$Daily_Return * 100
data_myor$MA20 <- as.numeric(stats::filter(data_myor$Price, rep(1 / 20, 20), sides = 1))
data_myor$Rolling_Vol_20 <- NA_real_
for(i in 20:nrow(data_myor))
{
  data_myor$Rolling_Vol_20[i] <- sd(data_myor$Daily_Return[(i - 19):i], na.rm = TRUE)
}
data_myor$Rolling_Vol_20_Pct <- data_myor$Rolling_Vol_20 * 100
write.csv(data_myor, "hasil_historis_dashboard.csv", row.names = FALSE)

libur_idx <- as.Date(c("2026-12-24", "2026-12-25", "2026-12-31", "2027-01-01", "2027-01-05"))
tanggal_bursa <- function(tanggal_akhir, n)
{
  tanggal_calon <- seq(tanggal_akhir + 1, by = "day", length.out = n * 3)
  hari <- as.POSIXlt(tanggal_calon)$wday
  tanggal_valid <- tanggal_calon[!(hari %in% c(0, 6)) & !(tanggal_calon %in% libur_idx)]
  tanggal_valid[seq_len(n)]
}

hasil_arima <- as.data.frame(f1)
hasil_arima$Hari <- seq_len(nrow(hasil_arima))
hasil_arima$Estimasi_Tanggal <- tanggal_bursa(max(data_myor$Date), nrow(hasil_arima))
hasil_arima$Perubahan_Titik_Pct <- (hasil_arima$`Point Forecast` - tail(data_myor$Price, 1)) / tail(data_myor$Price, 1) * 100
hasil_arima$Perubahan_Batas_Bawah_95_Pct <- (hasil_arima$`Lo 95` - tail(data_myor$Price, 1)) / tail(data_myor$Price, 1) * 100
hasil_arima$Perubahan_Batas_Atas_95_Pct <- (hasil_arima$`Hi 95` - tail(data_myor$Price, 1)) / tail(data_myor$Price, 1) * 100
hasil_arima$Lebar_Rentang_95_Pct <- (hasil_arima$`Hi 95` - hasil_arima$`Lo 95`) / tail(data_myor$Price, 1) * 100
write.csv(hasil_arima, "hasil_forecast_arima.csv", row.names = FALSE)

periode_ringkasan <- c(5, 10, 14)
hasil_ringkasan_horizon <- data.frame(
  Hari_Bursa = periode_ringkasan,
  Estimasi_Tanggal = hasil_arima$Estimasi_Tanggal[periode_ringkasan],
  Harga_Tengah = hasil_arima$`Point Forecast`[periode_ringkasan],
  Batas_Bawah = hasil_arima$`Lo 95`[periode_ringkasan],
  Batas_Atas = hasil_arima$`Hi 95`[periode_ringkasan],
  Perubahan_Bawah_Pct = hasil_arima$Perubahan_Batas_Bawah_95_Pct[periode_ringkasan],
  Perubahan_Atas_Pct = hasil_arima$Perubahan_Batas_Atas_95_Pct[periode_ringkasan]
)
write.csv(hasil_ringkasan_horizon, "hasil_ringkasan_horizon.csv", row.names = FALSE)

hasil_garch <- data.frame(
  Hari = seq_along(fitted(ramalMYOR)),
  Return_Forecast = as.numeric(fitted(ramalMYOR)),
  Sigma_Forecast  = as.numeric(sigma(ramalMYOR)),
  Return_Forecast_Pct = as.numeric(fitted(ramalMYOR)) * 100,
  Sigma_Forecast_Pct = as.numeric(sigma(ramalMYOR)) * 100,
  Estimasi_Tanggal = tanggal_bursa(max(data_myor$Date), length(fitted(ramalMYOR)))
)
write.csv(hasil_garch, "hasil_forecast_garch.csv", row.names = FALSE)

hasil_diagnostik <- data.frame(
  Uji = c("ADF Harga", "ADF Selisih Harga", "Ljung-Box ARIMA(1,1,1)",
          "Shapiro-Wilk Residual ARIMA", "Shapiro-Wilk Residual Return ARMA",
          "ARCH-LM Residual Return (lag 1)"),
  P_Value = c(adf.test(D.MYOR)$p.value, adf.test(d1)$p.value,
              Box.test(er, type = "Ljung-Box")$p.value,
              shapiro.test(er)$p.value,
              shapiro.test(err)$p.value,
              ArchTest(err, lag = 1, demean = TRUE)$p.value)
)
write.csv(hasil_diagnostik, "hasil_diagnostik.csv", row.names = FALSE)

hasil_residual <- data.frame(
  Date = data_myor$Date[seq_along(er)],
  Residual = as.numeric(er)
)
hasil_residual <- hasil_residual[is.finite(hasil_residual$Residual), ]
hasil_residual$Std_Residual <- as.numeric(scale(hasil_residual$Residual))
write.csv(hasil_residual, "hasil_residual_arima.csv", row.names = FALSE)

nama_model_arima <- c("ARIMA(0,1,0)", "ARIMA(1,1,0)", "ARIMA(0,1,1)",
                      "ARIMA(1,1,1)", "ARIMA(2,1,1)", "ARIMA(1,1,2)")
hasil_model_arima <- data.frame(
  Model = nama_model_arima,
  AIC = c(m1$aic, m2$aic, m3$aic, m4$aic, m5$aic, m6$aic),
  Status = ifelse(nama_model_arima == "ARIMA(1,1,1)", "Digunakan", "Kandidat")
)
write.csv(hasil_model_arima, "hasil_perbandingan_arima.csv", row.names = FALSE)
write.csv(data.frame(Set = rownames(accuracy_arima), accuracy_arima, row.names = NULL),
          "hasil_akurasi_arima.csv", row.names = FALSE)

nama_model_garch <- c("ARMA(1,1)-ARCH(1,0)", "ARMA(1,1)-ARCH(2,0)",
                      "ARMA(1,1)-GARCH(1,1)", "ARMA(1,1)-GARCH(1,2)")
ic_garch <- t(sapply(list(arc1fit, arc2fit, arc3fit, arc4fit), infocriteria))
hasil_model_garch <- data.frame(
  Model = nama_model_garch,
  AIC = ic_garch[, 1],
  BIC = ic_garch[, 2],
  Test_RMSE = eval_arch[, "RMSE"],
  Test_MAPE = eval_arch[, "MAPE"],
  Status = ifelse(nama_model_garch == "ARMA(1,1)-GARCH(1,1)", "Digunakan", "Kandidat")
)
write.csv(hasil_model_garch, "hasil_perbandingan_garch.csv", row.names = FALSE)
