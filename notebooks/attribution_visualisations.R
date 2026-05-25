library(tidyverse)
library(arrow)
library(jsonlite)
experiment_dir <- "outputs/finetune/attnlrp" 

process_tokenizer_dir <- function(dir){
  process_vocab_file <- function(vocab_file, parse_chapter) {
    if (parse_chapter){
      parse_func <- function(rec) {
        c(token_index=rec$token_index,token=rec$token, modality=rec$modality, chapter=rec$chapter) %>% as_tibble_row
      }
    } else {
      parse_func <- function(rec) {
        c(token_index=rec$token_index,token=rec$token, modality=rec$modality) %>% as_tibble_row
      }
    }
    fromJSON(vocab_file) %>% sapply(parse_func) %>% t %>% as_tibble %>% unnest(where(is.list))
  }
    
  
  base_vocab <- process_vocab_file(str_c(dir, "/vocabulary.json"), FALSE) %>% mutate(chapter = NA)
  diag_vocab <- process_vocab_file(str_c(dir, "/diagnosis/vocabulary.json"), TRUE)
  prescription_vocab <- process_vocab_file(str_c(dir, "/prescription/vocabulary.json"), TRUE)
  lab_vocab <- process_vocab_file(str_c(dir, "/lab/vocabulary.json"), FALSE) %>% mutate(chapter = NA)
  
  bind_rows(base_vocab, diag_vocab, prescription_vocab, lab_vocab) %>% 
    distinct()

}
tokens <- process_tokenizer_dir(str_c(experiment_dir, "/tokenizer")) %>% 
  mutate(token_index = token_index %>% as.integer())

patients = as_tibble(arrow::read_parquet("data/diabetes/metadata_ehr_golds.parquet",as_data_frame = FALSE)[,c("person_id", "label")])

attributions <- arrow::read_parquet(str_c(experiment_dir, "/attributions.parquet")) %>% 
  inner_join(tokens, by=c("code_index"="token_index")) %>% 
  inner_join(patients, by=c("pid"="person_id")) %>% 
  group_by(pid) %>% 
  mutate(patient_total_attribution = sum(abs(attribution)),
         patient_tokens = n(),) %>% 
  ungroup() %>% 
  mutate(normalized_attribution = attribution / patient_total_attribution)

  


# Select top Tokens -------------------------------------------------------

positive_code_attr <- attributions %>% 
  filter(label == 1) %>% 
  group_by(token, modality) %>% 
  summarise(
    patient_n = n_distinct(pid),
    attribution = sum(normalized_attribution),
    .groups = "drop"
  )

top_positive_codes <- positive_code_attr %>% 
  filter(patient_n >= 10) %>%
  group_by(modality) %>%
  top_n(wt=attribution, n=15)



negative_code_attr <- attributions %>% 
 filter(label == 0) %>% 
  group_by(token, modality) %>% 
  summarise(
    patient_n = n_distinct(pid),
    attribution = sum(normalized_attribution),
    .groups = "drop"
  )

top_negative_codes <- negative_code_attr %>% 
  filter(patient_n >= 500) %>%
  group_by(modality) %>%
  top_n(wt=attribution, n=-15)


top_tokens <- c(top_negative_codes$token, top_positive_codes$token)

top_attributions <- attributions %>%
  filter( token %in% top_tokens, modality == "lab") %>% 
  group_by(pid, token, label) %>% 
  summarise(
    values = mean(values),
    normalized_attribution = sum(normalized_attribution)
  )

attribution_order <- top_attributions %>%
  group_by(token) %>% 
  summarise(
    attribution = mean(normalized_attribution),
    .groups = "drop"
  ) %>% 
  arrange(attribution %>% abs)
  

top_attributions %>% 
  mutate(label = if_else(label == 1, "Type 1 Diabetes", "Type 2 Diabetes")) %>% 
  mutate(values = if_else(is.na(values),0, values,)) %>% 
  ggplot(mapping = aes(x=normalized_attribution, y=token %>% factor(levels= attribution_order$token))) +
  stat_summary_2d(
    aes(z = values),
    bins = c(x = 100, y = 60),
    fun = mean
  )  +
  scale_fill_gradient2(low="blue", high="red", mid = "gray80") +
  facet_grid(~label)+
  labs(x= "Relevance", fill="Laboratory Value", y="")+
  theme_minimal() 


icd10_names <- read_delim("data/documentation/icd10_disease_descriptions.tsv", delim = "\t")%>%
  select(code, level1_num)%>% 
  inner_join(read_delim("data/documentation/icd_colors.tsv", delim = "\t"),
       c("level1_num"="chapter")
  ) %>% 
  rename(chapter=level1_num)


attributions %>%
  filter(modality == "diagnosis") %>%
  mutate(token = str_replace(token,"^D", "")) %>% 
  inner_join(icd10_names, by=c("token"="code")) %>% 
  group_by(description,color,token, pid) %>% 
  summarise(
    normalized_attribution = sum(normalized_attribution) ,
    n = n(),
  .groups="drop") %>% 
  group_by(description,color) %>% 
  summarise(
    normalized_attribution = sum(normalized_attribution) / n_distinct(pid),
    n = sum(n)
  ) %>% 
  filter(n > 1000) %>% 
  ggplot(. ,mapping = aes(x=normalized_attribution, y=factor(description, levels = arrange(., desc(normalized_attribution)) %>%  pull(description)), fill=color )) +
  geom_col()  +
  labs(x= "Relevance", y="")+
  theme_minimal() +
  scale_fill_identity()+
  theme(axis.text.y = element_blank(),  panel.grid.major.y= element_blank())+
  xlim(-0.055, 0)



atc_names <- read_delim("data/documentation/atc_colors.tsv", delim = "\t")


attributions %>%
  filter(modality == "prescription") %>%
  inner_join(atc_names, by="chapter") %>% 
  group_by(description,color,token, pid) %>% 
  summarise(
    normalized_attribution = sum(normalized_attribution) ,
    n = n(),
    .groups="drop") %>% 
  group_by(description,color) %>% 
  summarise(
    normalized_attribution = sum(normalized_attribution) / n_distinct(pid),
    n = sum(n)
  ) %>% 
  filter(n > 1000) %>% 
  ggplot(. ,mapping = aes(x=normalized_attribution, y=factor(description, levels = arrange(., desc(normalized_attribution)) %>%  pull(description)), fill=color )) +
  geom_col()  +
  labs(x= "Relevance", y="")+
  theme_minimal() +
  scale_fill_identity()+
  theme(axis.text.y = element_blank(),  panel.grid.major.y= element_blank())+
  xlim(-0.055, 0)



