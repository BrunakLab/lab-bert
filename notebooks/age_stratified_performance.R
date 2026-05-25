library(tidyverse)
library(arrow)
library(lubridate)

performances <- read_csv("results/performance/age_stratified_performance_comparison.csv") 

preds <- read_parquet("outputs/embedding/combined_continuous-ehr-continuous-pretrain-100-none-no_pool/test_predictions.parquet")
metadata <- as_tibble(arrow::read_parquet("data/diabetes/diabetes_registry.parquet",as_data_frame = FALSE)[,c("person_id", "diabetes_date", "birthdate", "diabetes_type_icd_v2_ins36m")])

incidence <- metadata %>% 
  filter(year(diabetes_date) > 1995 & year(diabetes_date) < 2022 & days(diabetes_date - birthdate) > 18 * 365 ) %>% 
  mutate(
    upper=(as.integer(diabetes_date - birthdate) / 365 )%>% cut(breaks=c(0,seq(30,100,10)), labels=c(seq(30,100,10))) %>% as.character() %>% as.integer()
    ) %>% 
  group_by(upper) %>% 
  summarise(incidence = sum(diabetes_type_icd_v2_ins36m == "T1D") / n(),
            total_t1d = sum(diabetes_type_icd_v2_ins36m == "T1D"),
            n = n())



performances %>%
  mutate(
  mat = str_match(path, ".*?(\\d+)-(\\d+)\\.parquet"),
  lower = as.integer(mat[,2]),
  upper = as.integer(mat[,3])
) %>%
  filter(upper <= 80) %>% 
  select(-mat) %>% 
  filter(metric == "f1") %>% 
  inner_join(incidence, by="upper") %>% 
  ggplot(mapping = aes(x = upper))+
  geom_area(aes(y=incidence), alpha=0.2)+
  geom_point(aes(y = median))+
  geom_errorbar(aes(ymin = ci_low, ymax=ci_high), width=0)+
  labs(x="Age interval", y="F1 score")+
  theme_minimal()

