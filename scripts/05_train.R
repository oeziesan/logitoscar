#!/usr/bin/env Rscript
# Tahap 5 - Train conditional logit (fixed-effects logit, McFadden)
# Pakai survival::clogit. Grup = strata = ceremony, tepat satu winner per grup.
#
# Model PARSIMONIUS: budget & revenue saling kolinear (se besar, koef ~0) dan
# genre jarang memicu separasi/koefisien infinite. Jadi fitur dibatasi ke set
# inti yang stabil + genre populer:
#   runtime, vote_avg, vote_cnt(log), popularity, roi, is_english, genre_count
#   + genre populer.
# budget/revenue mentah tetap ada di data untuk audit, tapi tidak masuk model;
# efeknya direpresentasikan lewat roi (revenue/budget).
#
# Usage: Rscript scripts/05_train.R
# Env override (dipakai evaluator untuk refit subset):
#   LOGITOSCAR_TRAIN, LOGITOSCAR_COEF, LOGITOSCAR_META
# Output: coef.csv (term, estimate, se, z, p), reports/05_train_meta.txt

suppressPackageStartupMessages(library(survival))

root <- normalizePath(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)[1])), ".."))
env_or <- function(key, default) {
  v <- Sys.getenv(key, unset = "")
  if (nzchar(v)) v else default
}
infile  <- env_or("LOGITOSCAR_TRAIN", file.path(root, "data", "data_train.csv"))
outcoef <- env_or("LOGITOSCAR_COEF", file.path(root, "coef.csv"))
outmeta <- env_or("LOGITOSCAR_META", file.path(root, "reports", "05_train_meta.txt"))

# fitur model final (nama kolom z_ di data_train.csv)
FEATS <- c("z_runtime", "z_vote_avg", "z_vote_cnt", "z_popularity", "z_roi",
           "z_is_english", "z_genre_count",
           "z_genre_Drama", "z_genre_Comedy", "z_genre_Romance", "z_genre_Crime",
           "z_genre_Thriller", "z_genre_History", "z_genre_War", "z_genre_Adventure",
           "z_genre_Music", "z_genre_Science_Fiction")

d <- read.csv(infile, check.names = FALSE, stringsAsFactors = FALSE)
FEATS <- FEATS[FEATS %in% names(d)]
# buang fitur yang variansinya nol di subset (mis. refit train fold)
FEATS <- FEATS[vapply(FEATS, function(c) stats::var(d[[c]], na.rm = TRUE) > 0, logical(1))]

# buang fitur biner yang jarang bervariasi antar grup -> picu separasi/infinite beta.
# Ambang adaptif: fitur harus bervariasi (ada 0 dan 1) di >= 30% strata.
d$strata <- as.factor(d$ceremony)
di_janela <- split(d, d$strata)
keep <- vapply(FEATS, function(c) {
  var_groups <- sum(vapply(di_janela, function(g) {
    length(unique(round(g[[c]], 6))) > 1
  }, logical(1)))
  var_groups >= 0.30 * length(di_janela)
}, logical(1))
dropped <- FEATS[!keep]
if (length(dropped)) cat("dibuang (jarang, rawan separasi):", paste(dropped, collapse = ", "), "\n")
FEATS <- FEATS[keep]

for (c in FEATS) d[[c]] <- as.numeric(d[[c]])
d$winner <- as.integer(d$winner)

form <- as.formula(paste("winner ~", paste(FEATS, collapse = " + "), "+ strata(strata)"))
cat("jumlah film:", nrow(d), "| strata:", length(unique(d$strata)), "| fitur:", length(FEATS), "\n")

fit <- clogit(form, data = d)
s <- summary(fit)

# Model null (tanpa fitur): conditional logit null = tiap alternatif peluang 1/n_grup
# LL_null = sum_grup -log(n_film_dalam_grup). McFadden pseudo-R2 = 1 - LL/LL_null.
ll_model <- as.numeric(fit$loglik[2])
n_per_group <- table(d$strata)
ll_null <- -sum(log(as.numeric(n_per_group)))
pseudo_r2 <- 1 - (ll_model / ll_null)
# Adjusted McFadden (koreksi jumlah parameter)
k <- length(FEATS)
pseudo_r2_adj <- 1 - ((ll_model - k) / ll_null)

co <- data.frame(
  term     = rownames(s$coefficients),
  estimate = s$coefficients[, "coef"],
  se       = s$coefficients[, "se(coef)"],
  z        = s$coefficients[, "z"],
  p        = s$coefficients[, "Pr(>|z|)"],
  row.names = NULL,
  check.names = FALSE
)
write.csv(co, outcoef, row.names = FALSE)

# diagnostik
meta <- c(
  "=== Kondisi model ===",
  paste("n film :", nrow(d)),
  paste("n strata:", length(unique(d$strata))),
  paste("n fitur dipakai:", length(FEATS)),
  paste("concordance:", round(s$concordance[1], 4), "+/-", round(s$concordance[2], 4)),
  paste("likelihood ratio test p:", signif(s$logtest[3], 4)),
  paste("log-likelihood (model):", round(ll_model, 3)),
  paste("log-likelihood (null) :", round(ll_null, 3)),
  paste("McFadden pseudo-R2    :", round(pseudo_r2, 4)),
  paste("McFadden adj. R2      :", round(pseudo_r2_adj, 4)),
  "",
  "=== Koefisien (urut signifikansi) ==="
)
co2 <- co[order(co$p), ]
for (i in seq_len(nrow(co2))) {
  meta <- c(meta, sprintf("  %-24s est=%+.4f  se=%.4f  p=%.3g  %s",
    co2$term[i], as.numeric(co2$estimate[i]), as.numeric(co2$se[i]), as.numeric(co2$p[i]),
    ifelse(as.numeric(co2$estimate[i]) > 0, "(+)", "(-)")))
}

cm <- stats::cor(d[, FEATS])
hi <- which(abs(cm) > 0.7 & upper.tri(cm), arr.ind = TRUE)
meta <- c(meta, "", "=== Pasangan fitur korelasi > 0.7 ===")
if (nrow(hi) == 0) {
  meta <- c(meta, "(tidak ada)")
} else {
  for (i in seq_len(nrow(hi))) {
    meta <- c(meta, sprintf("  %s ~ %s: %.2f", FEATS[hi[i, 1]], FEATS[hi[i, 2]], cm[hi[i, 1], hi[i, 2]]))
  }
}

dir.create(dirname(outmeta), showWarnings = FALSE, recursive = TRUE)
writeLines(meta, outmeta)
cat(paste(meta, collapse = "\n"), "\n")
cat("\ncoef.csv ->", outcoef, "\n")
