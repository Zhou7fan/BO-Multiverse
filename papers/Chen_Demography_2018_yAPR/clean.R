suppressMessages({library(dplyr); library(tidyr); library(plm)})

gender <- read.csv('data-gender.csv', sep = ';', na.strings = c('NA', '')) %>%
  select(nomem_encr, geslacht) %>%
  distinct()

data <- read.csv('data-wave1-6.csv', sep = ';', na.strings = c('NA', '')) %>%
  left_join(read.csv('data-wave7-13.csv', sep = ';', na.strings = c('NA', '')),
            by = 'nomem_encr')

names(data)[2:53] <- paste(sep = '_', substr(names(data)[2:53], 1, 4),
                           substr(names(data)[2:53], 5, 5),
                           substr(names(data)[2:53], 6, 8))

long <- data %>%
  pivot_longer(cols = 2:53,
               names_to = c('questionnaire', 'wave', 'question'),
               names_sep = '_') %>%
  rename(id = 1) %>%
  mutate(question = as.numeric(question),
         question = case_when(
           question == 10 ~ 'happiness',
           question == 16 ~ 'satisfaction',
           question == 25 ~ 'cohabiting',
           question == 30 ~ 'married',
           TRUE ~ NA_character_)) %>%
  filter(!is.na(question)) %>%
  pivot_wider(names_from = question, values_from = value) %>%
  mutate(married    = ifelse(married == 2, 0, married),
         cohabiting = ifelse(cohabiting == 2, 0, cohabiting)) %>%
  group_by(id, wave) %>%
  summarise(happiness   = mean(happiness, na.rm = TRUE),
            satisfaction = mean(satisfaction, na.rm = TRUE),
            cohabiting  = mean(cohabiting, na.rm = TRUE),
            married     = mean(married, na.rm = TRUE),
            .groups = 'drop') %>%
  mutate(happiness   = ifelse(happiness %in% c(-9, 999) | is.nan(happiness), NA, happiness),
         satisfaction = ifelse(satisfaction %in% c(-9, 999) | is.nan(satisfaction), NA, satisfaction)) %>%
  left_join(gender, by = c('id' = 'nomem_encr'))

long <- long %>%
  mutate(ps = case_when(
    married == 1 & cohabiting == 1 ~ 2L,
    married == 0 & cohabiting == 1 ~ 1L,
    married == 0 & cohabiting == 0 ~ 0L,
    TRUE ~ NA_integer_))

d <- long %>%
  filter(geslacht == 2, !is.na(happiness), !is.na(ps)) %>%
  group_by(id) %>%
  filter(n() >= 2) %>%
  ungroup()

d <- d %>%
  group_by(id) %>%
  filter(any(ps %in% c(1L, 2L))) %>%
  ungroup() %>%
  group_by(id) %>%
  filter(n() >= 2) %>%
  ungroup()

d <- d %>% mutate(cohab = as.numeric(ps == 1), marr = as.numeric(ps == 2))

m_full <- plm(happiness ~ cohab + marr, data = d, index = c('id', 'wave'), model = 'within')
m_res  <- plm(happiness ~ I(cohab + marr), data = d, index = c('id', 'wave'), model = 'within')

rss_full <- sum(residuals(m_full)^2)
rss_res  <- sum(residuals(m_res)^2)
df2      <- m_full$df.residual
Fstat    <- ((rss_res - rss_full) / 1) / (rss_full / df2)
pval     <- pf(Fstat, 1, df2, lower.tail = FALSE)

cf <- coef(summary(m_full))
cat(sprintf('FEMALE FE: b_cohab = %.4f (SE %.4f); b_married = %.4f (SE %.4f)\n',
            cf['cohab', 'Estimate'], cf['cohab', 'Std. Error'],
            cf['marr',  'Estimate'], cf['marr',  'Std. Error']))
cat(sprintf('TEST marriage == cohabitation: F(1, %.0f) = %.4f, p = %.5f, N = %d obs, %d women\n',
            df2, Fstat, pval, nrow(d), length(unique(d$id))))

r <- sqrt(Fstat / (Fstat + df2))
d_est <- 2 * r / sqrt(1 - r^2)

cat(sprintf('COHENS_D %.4f\n', d_est))
cat(sprintf('STAT_INFO %s %.6f df=%.1f n=%d\n', 'F', Fstat, df2, nrow(d)))
