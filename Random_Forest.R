#  Downtime Vorhersage mit Random Forest

# Pakete laden
library(lubridate)   
library(dplyr)       
library(ranger)      
library(caret)       
library(pROC)        
library(ggplot2)
set.seed(42)         

# Daten einlesen
daten <- read.csv("MH25.csv", sep = ";")

# Zielvariable als Faktor mit 2 Levels umwandeln 
daten$DT_next30min <- factor(daten$DT_next30min, levels = c("Nein", "Ja"))

# Überflüssige Spalten löschen
loeschen <- c("Person_filled", "Dauer_sec", "DT_next15min", "DT_last1h", "DT_last8h", "Monat") 
daten <- daten[ , !(names(daten) %in% loeschen)]

# Datentypen anpassen
daten <- daten %>% mutate(
  Artikel_filled = as.factor(Artikel_filled),
  Schicht        = as.factor(Schicht),
  Season         = as.factor(Season),
  Wochentag      = as.factor(Wochentag)       
)

# Feature Engineering
daten$Zeitstempel <- dmy_hms(daten$Zeitstempel)   
daten <- daten %>% mutate(
  Stunde = hour(Zeitstempel),
  KW     = week(Zeitstempel),
  
# zyklische Kodierung der Stunde
Stunde_sin = sin(2*pi*Stunde/24),
Stunde_cos = cos(2*pi*Stunde/24),
  
# Zeit seit letztem Fehler (numerisch + Log‑Skalierung)
Min_seit_fehler = as.numeric(sub(",", ".", Time_last_fail_min)),
Log_Min_seit_fehler = log1p(Min_seit_fehler),
  
# Kombination Schicht + Artikel
Schicht_Artikel = interaction(Schicht, Artikel_filled, drop = TRUE)
) %>% select(-Zeitstempel)   

# Zeitlich sortieren + 80/20‑Split
daten <- daten[order(daten$KW, daten$Stunde), ]

n <- nrow(daten)
train_ende <- floor(0.8 * n)

train <- daten[1:train_ende, ]        
test  <- daten[(train_ende+1):n, ]    

# Klassengewichte 50:50 
häufigkeit <- table(train$DT_next30min)
gw <- c(Nein = 0.5 / (häufigkeit["Nein"] / nrow(train)),
        Ja   = 0.5 / (häufigkeit["Ja"]   / nrow(train)))

# Random‑Forest 
modell <- ranger(
  DT_next30min ~ .,
  data            = train,
  num.trees       = 100,           
  class.weights   = gw,           
  probability     = TRUE,         
  importance      = "impurity" 
)

# Feature Importance
imp <- as.data.frame(modell$variable.importance, stringsAsFactors = FALSE)           
                    
colnames(imp) <- "Importance"
imp$Feature <- rownames(imp)

# absteigend sortieren 
imp <- imp[order(imp$Importance, decreasing = TRUE), ]

# Balkendiagramm erstellen
ggplot(imp, aes(x = reorder(Feature, Importance), y = Importance)) +
  geom_col() +
  coord_flip() +
  labs(title = "Feature Importance – Random Forest",
       x = NULL,
       y = "Bedeutung (Gini-Gain)") +
  theme_minimal(base_size = 12)

# Vorhersage auf Testdaten
wahrs <- predict(modell, test, type = "response")$predictions[,"Ja"]

# ROC-Objekt erzeugen
roc_obj <- roc(
  response  = test$DT_next30min,   
  predictor = wahrs,               
  levels    = c("Nein", "Ja"),     
  direction = "<"                  
)

# Plot erstellen
plot(
  roc_obj,
  main = sprintf("ROC – Random Forest  (AUC = %.3f)", auc(roc_obj)),
  legacy.axes = FALSE           
)

# AUC-Beschriftung ins Diagramm schreiben
text(0.6, 0.4, labels = sprintf("AUC: %.3f", auc(roc_obj)))

# Schwelle 0.50 
vorh <- factor(ifelse(wahrs > 0.5, "Ja", "Nein"), levels = c("Nein","Ja"))

# Confusion‑Matrix + Kennzahlen 
cat("\n--- Confusion‑Matrix ---\n")
print(confusionMatrix(vorh, test$DT_next30min, positive = "Ja"))