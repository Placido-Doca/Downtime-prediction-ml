#Dowentime Vorhersage mit Logistic Regression

#Bibliotheken einbinden
library(caret)
library(pROC)

set.seed (2025)


#CSV einlesen
mh = read.csv("MH25.csv", sep=";")
summary(mh)


# Merkmale faktorisieren
mh$Artikel_filled = as.factor(mh$Artikel_filled)
mh$Person_filled = as.factor(mh$Person_filled)
mh$Schicht = as.factor(mh$Schicht)
mh$Wochentag = as.factor(mh$Wochentag)
mh$Monat = as.factor(mh$Monat)
mh$DT_now = factor(mh$DT_now, levels = c("Nein", "Ja")) #Level Nein soll FALSE / 0 entsprechen und Ja TRUE / 1  
mh$DT_last15min = factor(mh$DT_last15min, levels = c("Nein", "Ja"))
mh$DT_last1h = factor(mh$DT_last1h, levels = c("Nein", "Ja"))
mh$DT_last8h = factor(mh$DT_last8h, levels = c("Nein", "Ja"))
mh$DT_next15min = factor(mh$DT_next15min, levels = c("Nein", "Ja"))
mh$DT_next30min = factor(mh$DT_next30min, levels = c("Nein", "Ja"))
mh$isWeekend = factor(mh$isWeekend, levels = c("Nein", "Ja"))
mh$Season = as.factor(mh$Season)
mh$Time_last_fail_min<- as.numeric(sub(",", ".", mh$Time_last_fail_min, fixed = TRUE))


#Merkmale entfernen
mh = mh[ , !(names(mh) %in% c("Person_filled","Zeitstempel","Dauer_sec", "DT_next15min", "DT_last1h","DT_last8h", "Wochentag", "Monat")) ]


#Verteilung der Zielvariable prüfen
Zielvariablenverteilung = table(mh$DT_next30min)
print(Zielvariablenverteilung)


#Gewichte für 50% / 50% erstellen
#Für "Nein" (0.5 / (10509 / 16069)) = Faktor 0.7645
#Für "Ja" (0.5 / 5560/16069) = Faktor 1.4450
anzahl0 = as.numeric(Zielvariablenverteilung["Nein"])
anzahl1 = as.numeric(Zielvariablenverteilung["Ja"])
weight0 = 0.5 / (anzahl0 / nrow(mh)) #Gewicht für "Nein"
weight1 = 0.5 / (anzahl1 / nrow(mh)) #Gewicht für "Ja"
print(weight0)
print(weight1)


#Gewichte in Datenframe einfügen
mh$weights = ifelse(mh$DT_next30min == "Nein", weight0, weight1) 


# Daten sind chronologisch von neu nach alt, also oberen Teil in Test und unteren Teil in Train
mh_index = nrow(mh)
test_split = mh[1:(mh_index*0.3),]
train_split = mh[(mh_index*0.3):mh_index,]


# Beim Split werden alle Levels übergeben, auch wenn sie keine Beobachtung haben
train_split = droplevels(train_split)
test_split = droplevels(test_split)


#Numerische Kategoriale Werte Level müssen alle auch in Trainset drin sein
levels_mh = levels(mh$Artikel_filled)
levels_train = levels(train_split$Artikel_filled)
missing_lvl_train = setdiff(levels_mh, levels_train) #Vergleich welche Level nicht in Train sind
print (missing_lvl_train)
index_missinglevel = which(mh$Artikel_filled == missing_lvl_train) #Alle Indexe für das fehlende Level aus mh holen
new_split_index = max(index_missinglevel) #größten Wert für neuen Split nehmen
train_newsplit = mh[new_split_index: mh_index,]   
test_newsplit = mh[1:new_split_index -1,]
train_newsplit = droplevels(train_newsplit)
test_newsplit = droplevels(test_newsplit)


#Weights rausnehmen damit sie nicht skaliert werden
train_no_weight = train_newsplit[, !(names(train_newsplit) %in% c("weights"))] 
train_weight = train_newsplit$weights
test_no_weight = test_newsplit[, !(names(test_newsplit) %in% c("weights"))]
test_weight = test_newsplit$weights


#Skalieren 
scaler = preProcess(train_no_weight, method = c("center", "scale"))
train_data = predict(scaler, train_no_weight)
test_data = predict(scaler, test_no_weight)


#Modelling
model = glm(DT_next30min ~ ., data = train_data, family = binomial, weights = train_weight)
summary(model)


# Modell auf Test Set testen
vorhersage = predict(model, newdata = test_data, type = "response")
vorhersage_klassen = ifelse(vorhersage > 0.5, "Ja", "Nein") 
vorhersage_klassen = factor(vorhersage_klassen, levels = c("Nein", "Ja"))


#Konfusions Matrix und ROC Kurve
confusionMatrix(vorhersage_klassen, test_data$DT_next30min)
rocplot = roc(test_data$DT_next30min, vorhersage, levels = c("Nein", "Ja"))
coords(rocplot, "best", ret = "threshold", best.method="closest.topleft")
#Bester Cutoff wäre 0.4066


vorhersage_klassen_new_cutoff = ifelse(vorhersage > 0.4066, "Ja", "Nein")
vorhersage_klassen_new_cutoff = factor(vorhersage_klassen_new_cutoff, levels = c("Nein", "Ja"))
confusionMatrix(vorhersage_klassen_new_cutoff, test_data$DT_next30min)

rocplot = roc(test_data$DT_next30min, vorhersage, levels = c("Nein", "Ja"))
plot(rocplot,main = sprintf("ROC – Logit (AUC = %.3f)", auc(rocplot)),legacy.axes = FALSE)

