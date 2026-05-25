library(tidyverse)

extract_metadata <- function(df){
  return (df %>% mutate(data_source=experiment %>% str_split_i("-",1),
  label_type=experiment %>% str_split_i("-", 2),
  lab_embedding=experiment %>% str_split_i("-", 3),
  initialization=experiment %>% str_split_i("-", 4),
  train_fraction=experiment %>% str_split_i("-", 5) %>% as.numeric(),
  code_embedding=experiment %>% str_split_i("-", 6),
  embedding_pool=experiment %>% str_split_i("-", 7)
  ) %>% 
  mutate(
    embedding_pool = if_else(embedding_pool == "pooled", "Linear classifier", "LSTM classifier") %>% factor(levels=c("LSTM classifier", "Linear classifier"))
  )
  )
}

lab_comparison <- read_csv("results/performance/lab_performance_comparison.csv") %>%
  extract_metadata()


lab_plot_data <- lab_comparison %>% 
  mutate(label=case_when(
    code_embedding == "one_hot" ~ "One-hot",
    code_embedding == "embed" ~ "Randomly initialized",
    lab_embedding == "continuous" ~ "Lab-BERT embedding",
    lab_embedding == "value_only" ~ "Discrete value embedding",
    lab_embedding == "flag" ~ "Additive test and discrete value embedding",
    data_source == "lab_joint" ~ "Joint test and discrete value embedding",
    lab_embedding == "code_only" ~ "Test embedding",
    
  ) %>% factor( levels=c(
    "One-hot",
    "Randomly initialized",
    "Discrete value embedding",
    "Test embedding",
    "Joint test and discrete value embedding",
    "Additive test and discrete value embedding",
    "Lab-BERT embedding"
  )
  ))


# One hot only, Embed only, lab 1-5 all split on pooled
lab_plot_data %>% 
  filter(metric == "f1") %>% 
  ggplot(aes(x=label, y=median))+
  geom_point()+
  geom_errorbar(aes(ymin = ci_low, ymax=ci_high), width=0)+
  facet_grid(rows=vars(embedding_pool)) + 
  theme_bw()+
  theme(legend.position = "bottom", axis.text.x = element_text(angle=45, hjust=1, vjust=1))+
  labs(x="", y="F1 Score")

# Best lab, best lab + one hot , Combined, none + one_hot
modality_comparison <- read_csv("results/performance/modality_performance_comparison.csv") %>%
  extract_metadata()

modality_plot_data <- modality_comparison %>% 
  mutate(label=case_when(
    (data_source == "lab_continuous") & (code_embedding == "none") ~ "Laboratory",
    (data_source == "lab_continuous") & (code_embedding == "one_hot") ~ "Laboratory plus one-hot",
    (data_source == "combined_continuous") & (code_embedding == "none") & (initialization == "pretrain") ~ "Lab-BERT",
    (data_source == "combined_continuous") & (code_embedding == "one_hot") & (initialization == "pretrain")  ~ "Lab-BERT plus one-hot",
    (data_source == "combined_continuous") & (code_embedding == "none") & (initialization == "finetune") ~ "Fine-tuned Lab-BERT",
    (data_source == "combined_continuous") & (code_embedding == "one_hot") & (initialization == "finetune")  ~ "Fine-tuned Lab-BERT plus one-hot",

  ) %>% factor( levels=c(
    "Laboratory",
    "Laboratory plus one-hot",
    "Lab-BERT",
    "Lab-BERT plus one-hot",
    "Fine-tuned Lab-BERT",
    "Fine-tuned Lab-BERT plus one-hot"
  )
  ))

modality_plot_data %>% 
  filter(metric == "f1") %>% 
  ggplot(aes(x=label, y=median))+
  geom_point()+
  geom_errorbar(aes(ymin = ci_low, ymax=ci_high), width=0)+
  facet_grid(rows=vars(embedding_pool)) + 
  theme_bw()+
  theme(legend.position = "bottom", axis.text.x = element_text(angle=45, hjust=1, vjust=1))+
  labs(x="", y="F1 score")



 # Combined pretrained and finetuned at less and less data
finetune_comparison <- read_csv("results/performance/finetune_performance_comparison.csv") %>%
  extract_metadata()

finetune_comparison %>% 
  filter(metric == "f1" & str_starts(data_source, "combined")) %>% 
  mutate(label=case_when(
    initialization == "pretrain" ~ "Lab-BERT",
    initialization == "noembed" ~ "Randomly initialized",
    initialization == "finetune" ~ "Fine-tuned Lab-BERT",
  ) %>% factor( levels=c(
    "Randomly initialized",
    "Lab-BERT",
    "Fine-tuned Lab-BERT"
  )
  )) %>% 
  ggplot(aes(x=train_fraction, y=median, color=label))+
  geom_line()+
  geom_point() +
  geom_errorbar(aes(ymin = ci_low, ymax= ci_high), width=0)+
  facet_grid(vars(embedding_pool)) +
  theme_bw()+
  theme(legend.position = "bottom")+
labs(x="% Training Data", y="F1 score", color="")
 
