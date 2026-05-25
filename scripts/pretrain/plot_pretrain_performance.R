library(tidyverse)

performances_mlm <- read_csv("results/pretrain_mlm_performance.csv") 
performances_total <- read_csv("results/pretrain_total_performance.csv") 

performances <- performances_total %>% 
  left_join(performances_mlm, by=c("data_type", "model_label", "embed", "model_size")) %>% 
  mutate(loss = if_else(is.na(loss.x), loss.y, loss.x),
         label = case_when(
           data_type == "combined_continuous" ~ "Combined data (continuous lab embedding)",
           data_type == "lab_continuous" ~ "Continuous lab embedding",
           data_type == "lab_joint" ~ "Joint lab and value embedding",
           embed == "flag" ~ "Code + flag value embedding",
           embed == "code_only" ~ "Code embedding",
           embed == "value_only" ~ "Flag value embedding"
           
           
           
         ))

breaks <- sort(unique(performances$model_size))
labels <- map(breaks, \(x) if (x > 1) round(x,0) else round(x, 1))
performances %>%
  filter(data_type != "combined_continuous") %>% 
  ggplot(mapping = aes(x=model_size, y=loss, color=label))+
  geom_point()+
  geom_line()+
  theme_minimal()+
  scale_x_continuous(trans = "log10", breaks=breaks, labels=labels)+
  labs(x="Model Size (M parameters)", y="Pretraining Loss", color="Data Type")+ 
  theme(axis.text.x = element_text(angle = 45, vjust = 1, hjust = 1),
        axis.minor.ticks.x.top  = element_line(linetype = "dashed"))

performances %>%
  filter(data_type == "combined_continuous") %>% 
  ggplot(mapping = aes(x=model_size, y=loss))+
  geom_point()+
  geom_smooth(color="black",se=FALSE)+
  theme_minimal()+
  scale_x_continuous(trans = "log10", breaks=breaks)+
  labs(x="Model Size (M parameters)", y="Pretraining Loss", color="Data Type")+ 
  theme(axis.text.x = element_text(angle = 45, vjust = 1, hjust = 1),
        axis.minor.ticks.x.top  = element_line(linetype = "dashed"))
