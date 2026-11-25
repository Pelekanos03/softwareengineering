# 7. Συμπεράσματα

Το αρχείο περιέχει 29 λανθασμένα timestamps σε 22 περιπτώσεις, σε τέσσερις κατηγορίες που ανιχνεύονται με απλούς, επαληθεύσιμους κανόνες. Τα λάθη αυτά αλλοιώνουν σημαντικά τα μοντέλα διαδικασίας: ο α-miner παράγει μη sound δίκτυο, ο heuristic miner κρύβει τα λάθη ως θόρυβο και ο inductive miner γίνεται υπερβολικά γενικός. Μετά τη διόρθωση, και οι τρεις αλγόριθμοι ανακαλύπτουν το ίδιο, σωστό ακολουθιακό μοντέλο.

Στη διόρθωση, η απλή στατιστική μέθοδος αποδείχθηκε εξίσου ακριβής με τη μηχανική μάθηση, γιατί στα δεδομένα δεν υπάρχει πληροφορία που να εξηγεί τη διακύμανση των χρόνων. Τα LLM είναι πιο χρήσιμα όταν γράφουν κώδικα που εκτελείται πάνω στα δεδομένα, αντί να υπολογίζουν τα ίδια. Αυτή η αρχή εφαρμόστηκε σε όλο το σύστημα (ερωτήματα 3, 4, 5) και κάνει κάθε απάντηση ελέγξιμη.

## Βιβλιογραφία

- van der Aalst, W. M. P. (2016). *Process Mining: Data Science in Action* (2nd ed.). Springer.
- van der Aalst, W. M. P., Weijters, A. J. M. M., & Maruster, L. (2004). Workflow mining: Discovering process models from event logs. *IEEE Transactions on Knowledge and Data Engineering*, 16(9), 1128–1142.
- Weijters, A. J. M. M., & van der Aalst, W. M. P. (2003). Rediscovering workflow models from event-based data using Little Thumb. *Integrated Computer-Aided Engineering*, 10(2), 151–162.
- Leemans, S. J. J., Fahland, D., & van der Aalst, W. M. P. (2013). Discovering block-structured process models from event logs – A constructive approach. *Petri Nets 2013*, LNCS 7927, 311–329.
- Berti, A., van Zelst, S. J., & van der Aalst, W. M. P. (2019). Process Mining for Python (PM4Py): Bridging the gap between process- and data science. *ICPM Demo Track*.
- Bose, R. P. J. C., Mans, R. S., & van der Aalst, W. M. P. (2013). Wanna improve process mining results? *IEEE Symposium on Computational Intelligence and Data Mining (CIDM)*, 127–134.
- Suriadi, S., Andrews, R., ter Hofstede, A. H. M., & Wynn, M. T. (2017). Event log imperfection patterns for process mining: Towards a systematic approach to cleaning event logs. *Information Systems*, 64, 132–150.
- Dixit, P. M., Suriadi, S., Andrews, R., Wynn, M. T., ter Hofstede, A. H. M., Buijs, J. C. A. M., & van der Aalst, W. M. P. (2018). Detection and interactive repair of event ordering imperfection in process logs. *CAiSE 2018*, LNCS 10816, 274–290.
- Rogge-Solti, A., Mans, R. S., van der Aalst, W. M. P., & Weske, M. (2013). Improving documentation by repairing event logs. *PoEM 2013*, LNBIP 165, 129–144.
- Song, S., Cao, Y., & Wang, J. (2016). Cleaning timestamps with temporal constraints. *Proceedings of the VLDB Endowment*, 9(10), 708–719.
- Little, R. J. A., & Rubin, D. B. (2019). *Statistical Analysis with Missing Data* (3rd ed.). Wiley.
- Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
- Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *Annals of Statistics*, 29(5), 1189–1232.
- Tax, N., Verenich, I., La Rosa, M., & Dumas, M. (2017). Predictive business process monitoring with LSTM neural networks. *CAiSE 2017*, LNCS 10253, 477–492.
- Berti, A., Schuster, D., & van der Aalst, W. M. P. (2023). Abstractions, scenarios, and prompt definitions for process mining with LLMs: A case study. *BPM 2023 Workshops*.
- Chen, M., et al. (2021). Evaluating large language models trained on code. *arXiv:2107.03374*.
- Ji, Z., et al. (2023). Survey of hallucination in natural language generation. *ACM Computing Surveys*, 55(12), 1–38.
