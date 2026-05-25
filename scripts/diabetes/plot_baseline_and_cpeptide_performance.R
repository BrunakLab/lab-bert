library(tidyverse)

performances_baseline <- read_csv("results/performance/baseline_performance_comparison.csv") 
performances_cpeptide <- read_csv("results/performance/finetune_cpeptide_performance_comparison.csv") 
performances_genetics <- read_csv("results/performance/genetics_performance_comparison.csv") 


performances_baseline %>%
  filter(metric == "f1") %>% 
  mutate(
    label=case_when(
      experiment == 'bmi' ~ experiment %>% str_to_upper(),
      experiment == 'age'  ~ experiment %>% str_to_title(),
      experiment == 'logistic' ~ 'Logistic regression',
      .default = "LSTM Lab-BERT") %>% 
      factor( levels=c(
      "Age",
      "BMI",
      "Logistic regression",
      "LSTM Lab-BERT"
         ))
    ) %>% 
  ggplot(mapping = aes(x=label, y=median))+
  geom_point(size=3)+
  geom_errorbar(aes(ymin = ci_low, ymax=ci_high), width=0)+
  theme_minimal()+
  labs(x="", y="F1 score")


performances_cpeptide %>%
  filter(metric == "f1") %>% 
  mutate(label=case_when(
    experiment == "pretrain-random-train-none" ~ "Randomly initialized embedding",
    experiment == "pretrain-embedding-train-none" ~ "Reinitialized Lab-BERT head",
    experiment == "pretrain-embedding-no_train-pretrain" ~ "Frozen Lab-BERT head",
    experiment == "pretrain-embedding-train-pretrain" ~ "Warm-start Lab-BERT head",
    experiment == "finetune-embedding-train-finetune" ~ "Fine-tuned Lab-BERT head"
  ) %>% factor( levels=c(
    "Randomly initialized embedding",
    "Reinitialized Lab-BERT head",
    "Frozen Lab-BERT head",
    "Warm-start Lab-BERT head",
    "Fine-tuned Lab-BERT head"
  ))) %>% 
  ggplot(mapping = aes(x=label, y=median))+
  geom_point()+
  geom_errorbar(aes(ymin = ci_low, ymax=ci_high), width=0)+
  theme_minimal()+
  labs(x="", y="F1 score")+
  theme(axis.text.x = element_text(angle = 45, vjust = 1, hjust = 1))

performances_genetics %>% 
  filter(metric == "f1") %>% 
  mutate(label=case_when(
    experiment == "genetics" ~ "T1D GRS",
    experiment == "pretrain_init-no_pool" ~ "Soft initialized classifier",
    experiment == "random_init-no_pool" ~ "Retrained classifier",
    experiment == "combined_continuous-ehr-continuous-pretrain-100-none-no_pool" ~ "No genetic integration",
    .default = NA
  ) %>% 
    factor( levels=c(
    "T1D GRS",
    "Retrained classifier",
    "Soft initialized classifier",
    "No genetic integration"
  ))) %>% 
  filter(!is.na(label)) %>% 
  ggplot(mapping = aes(x=label, y=median))+
  geom_point()+
  geom_errorbar(aes(ymin = ci_low, ymax=ci_high), width=0)+
  theme_minimal()+
  labs(x="", y="F1 score")+
  theme(axis.text.x = element_text(angle = 0, vjust = 1, hjust = 0.5))
