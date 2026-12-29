import Audit
open Audit
namespace Records
set_option maxRecDepth 10000
set_option maxHeartbeats 4000000
def scale : Int := 59922600418238783495238549758004131051748000000
def d14s02500 : List Row := [
  ⟨10042, 250, 4180, 2240⟩, -- hellaswag_zeroshot
  ⟨2117, 0, 240, 240⟩, -- jeopardy
  ⟨20321, 0, 3680, 3680⟩, -- bigbench_qa_wikidata
  ⟨2376, 250, 6320, 5093⟩, -- arc_easy
  ⟨1172, 250, 3220, 960⟩, -- arc_challenge
  ⟨100, 500, 6300, 2600⟩, -- copa
  ⟨1221, 200, 3300, 1625⟩, -- commonsense_qa
  ⟨1838, 500, 7200, 4400⟩, -- piqa
  ⟨500, 250, 3340, 1120⟩, -- openbook_qa
  ⟨5153, 0, 3500, 3500⟩, -- lambada_openai
  ⟨10042, 250, 4100, 2133⟩, -- hellaswag
  ⟨273, 500, 5971, 1941⟩, -- winograd
  ⟨1267, 500, 5200, 400⟩, -- winogrande
  ⟨1000, 0, 1160, 1160⟩, -- bigbench_dyck_languages
  ⟨230, 200, 2304, 380⟩, -- agi_eval_lsat_ar
  ⟨1320, 0, 4380, 4380⟩, -- bigbench_cs_algorithms
  ⟨210, 0, 1571, 1571⟩, -- bigbench_operators
  ⟨32, 0, 0, 0⟩, -- bigbench_repeat_copy_logic
  ⟨10570, 0, 2300, 2300⟩, -- squad
  ⟨7983, 0, 1560, 1560⟩, -- coqa
  ⟨3270, 620, 4480, -4526⟩, -- boolq
  ⟨10000, 91, 2420, 1661⟩] -- bigbench_language_identification
theorem d14s02500_ok : valid scale d14s02500 1746 = true ∧
    0 < (d14s02500.filter impossible).length := by decide +kernel
#print axioms d14s02500_ok
def d14s05000 : List Row := [
  ⟨10042, 250, 4740, 2987⟩, -- hellaswag_zeroshot
  ⟨2117, 0, 540, 540⟩, -- jeopardy
  ⟨20321, 0, 3900, 3900⟩, -- bigbench_qa_wikidata
  ⟨2376, 250, 6880, 5840⟩, -- arc_easy
  ⟨1172, 250, 3720, 1627⟩, -- arc_challenge
  ⟨100, 500, 7000, 4000⟩, -- copa
  ⟨1221, 200, 3240, 1550⟩, -- commonsense_qa
  ⟨1838, 500, 7460, 4920⟩, -- piqa
  ⟨500, 250, 3500, 1333⟩, -- openbook_qa
  ⟨5153, 0, 3240, 3240⟩, -- lambada_openai
  ⟨10042, 250, 4580, 2773⟩, -- hellaswag
  ⟨273, 500, 6227, 2454⟩, -- winograd
  ⟨1267, 500, 5320, 640⟩, -- winogrande
  ⟨1000, 0, 1180, 1180⟩, -- bigbench_dyck_languages
  ⟨230, 200, 2957, 1196⟩, -- agi_eval_lsat_ar
  ⟨1320, 0, 4040, 4040⟩, -- bigbench_cs_algorithms
  ⟨210, 0, 1476, 1476⟩, -- bigbench_operators
  ⟨32, 0, 0, 0⟩, -- bigbench_repeat_copy_logic
  ⟨10570, 0, 2720, 2720⟩, -- squad
  ⟨7983, 0, 1880, 1880⟩, -- coqa
  ⟨3270, 620, 5620, -1526⟩, -- boolq
  ⟨10000, 91, 2940, 2233⟩] -- bigbench_language_identification
theorem d14s05000_ok : valid scale d14s05000 2227 = true ∧
    0 < (d14s05000.filter impossible).length := by decide +kernel
#print axioms d14s05000_ok
def d14s07500 : List Row := [
  ⟨10042, 250, 4940, 3253⟩, -- hellaswag_zeroshot
  ⟨2117, 0, 780, 780⟩, -- jeopardy
  ⟨20321, 0, 4700, 4700⟩, -- bigbench_qa_wikidata
  ⟨2376, 250, 6940, 5920⟩, -- arc_easy
  ⟨1172, 250, 3900, 1867⟩, -- arc_challenge
  ⟨100, 500, 6500, 3000⟩, -- copa
  ⟨1221, 200, 3800, 2250⟩, -- commonsense_qa
  ⟨1838, 500, 7360, 4720⟩, -- piqa
  ⟨500, 250, 3640, 1520⟩, -- openbook_qa
  ⟨5153, 0, 3900, 3900⟩, -- lambada_openai
  ⟨10042, 250, 4900, 3200⟩, -- hellaswag
  ⟨273, 500, 6190, 2381⟩, -- winograd
  ⟨1267, 500, 5140, 280⟩, -- winogrande
  ⟨1000, 0, 1440, 1440⟩, -- bigbench_dyck_languages
  ⟨230, 200, 2435, 543⟩, -- agi_eval_lsat_ar
  ⟨1320, 0, 4460, 4460⟩, -- bigbench_cs_algorithms
  ⟨210, 0, 1571, 1571⟩, -- bigbench_operators
  ⟨32, 0, 312, 312⟩, -- bigbench_repeat_copy_logic
  ⟨10570, 0, 3360, 3360⟩, -- squad
  ⟨7983, 0, 2340, 2340⟩, -- coqa
  ⟨3270, 620, 5440, -2000⟩, -- boolq
  ⟨10000, 91, 2540, 1793⟩] -- bigbench_language_identification
theorem d14s07500_ok : valid scale d14s07500 2345 = true ∧
    0 < (d14s07500.filter impossible).length := by decide +kernel
#print axioms d14s07500_ok
def d14s10000 : List Row := [
  ⟨10042, 250, 5220, 3627⟩, -- hellaswag_zeroshot
  ⟨2117, 0, 940, 940⟩, -- jeopardy
  ⟨20321, 0, 4780, 4780⟩, -- bigbench_qa_wikidata
  ⟨2376, 250, 6960, 5947⟩, -- arc_easy
  ⟨1172, 250, 3980, 1973⟩, -- arc_challenge
  ⟨100, 500, 6400, 2800⟩, -- copa
  ⟨1221, 200, 2220, 275⟩, -- commonsense_qa
  ⟨1838, 500, 7540, 5080⟩, -- piqa
  ⟨500, 250, 3660, 1547⟩, -- openbook_qa
  ⟨5153, 0, 3780, 3780⟩, -- lambada_openai
  ⟨10042, 250, 5220, 3627⟩, -- hellaswag
  ⟨273, 500, 6520, 3040⟩, -- winograd
  ⟨1267, 500, 5400, 800⟩, -- winogrande
  ⟨1000, 0, 1440, 1440⟩, -- bigbench_dyck_languages
  ⟨230, 200, 2478, 598⟩, -- agi_eval_lsat_ar
  ⟨1320, 0, 4300, 4300⟩, -- bigbench_cs_algorithms
  ⟨210, 0, 1571, 1571⟩, -- bigbench_operators
  ⟨32, 0, 312, 312⟩, -- bigbench_repeat_copy_logic
  ⟨10570, 0, 3520, 3520⟩, -- squad
  ⟨7983, 0, 2500, 2500⟩, -- coqa
  ⟨3270, 620, 5520, -1789⟩, -- boolq
  ⟨10000, 91, 2680, 1947⟩] -- bigbench_language_identification
theorem d14s10000_ok : valid scale d14s10000 2392 = true ∧
    0 < (d14s10000.filter impossible).length := by decide +kernel
#print axioms d14s10000_ok
def d14s12500 : List Row := [
  ⟨10042, 250, 5460, 3947⟩, -- hellaswag_zeroshot
  ⟨2117, 0, 1280, 1280⟩, -- jeopardy
  ⟨20321, 0, 4680, 4680⟩, -- bigbench_qa_wikidata
  ⟨2376, 250, 7260, 6347⟩, -- arc_easy
  ⟨1172, 250, 4020, 2027⟩, -- arc_challenge
  ⟨100, 500, 6400, 2800⟩, -- copa
  ⟨1221, 200, 3220, 1525⟩, -- commonsense_qa
  ⟨1838, 500, 7700, 5400⟩, -- piqa
  ⟨500, 250, 3720, 1627⟩, -- openbook_qa
  ⟨5153, 0, 4120, 4120⟩, -- lambada_openai
  ⟨10042, 250, 5440, 3920⟩, -- hellaswag
  ⟨273, 500, 6557, 3114⟩, -- winograd
  ⟨1267, 500, 5540, 1080⟩, -- winogrande
  ⟨1000, 0, 1180, 1180⟩, -- bigbench_dyck_languages
  ⟨230, 200, 2435, 543⟩, -- agi_eval_lsat_ar
  ⟨1320, 0, 4260, 4260⟩, -- bigbench_cs_algorithms
  ⟨210, 0, 1810, 1810⟩, -- bigbench_operators
  ⟨32, 0, 312, 312⟩, -- bigbench_repeat_copy_logic
  ⟨10570, 0, 3320, 3320⟩, -- squad
  ⟨7983, 0, 2580, 2580⟩, -- coqa
  ⟨3270, 620, 5720, -1263⟩, -- boolq
  ⟨10000, 91, 2620, 1881⟩] -- bigbench_language_identification
theorem d14s12500_ok : valid scale d14s12500 2568 = true ∧
    0 < (d14s12500.filter impossible).length := by decide +kernel
#print axioms d14s12500_ok
def d22s05000 : List Row := [
  ⟨10042, 250, 4200, 2267⟩, -- hellaswag_zeroshot
  ⟨2117, 0, 220, 220⟩, -- jeopardy
  ⟨20321, 0, 3860, 3860⟩, -- bigbench_qa_wikidata
  ⟨2376, 250, 6340, 5120⟩, -- arc_easy
  ⟨1172, 250, 3260, 1013⟩, -- arc_challenge
  ⟨100, 500, 5900, 1800⟩, -- copa
  ⟨1221, 200, 2460, 575⟩, -- commonsense_qa
  ⟨1838, 500, 7320, 4640⟩, -- piqa
  ⟨500, 250, 3420, 1227⟩, -- openbook_qa
  ⟨5153, 0, 3320, 3320⟩, -- lambada_openai
  ⟨10042, 250, 4120, 2160⟩, -- hellaswag
  ⟨273, 500, 5824, 1648⟩, -- winograd
  ⟨1267, 500, 5220, 440⟩, -- winogrande
  ⟨1000, 0, 1080, 1080⟩, -- bigbench_dyck_languages
  ⟨230, 200, 2739, 924⟩, -- agi_eval_lsat_ar
  ⟨1320, 0, 4440, 4440⟩, -- bigbench_cs_algorithms
  ⟨210, 0, 1381, 1381⟩, -- bigbench_operators
  ⟨32, 0, 312, 312⟩, -- bigbench_repeat_copy_logic
  ⟨10570, 0, 2320, 2320⟩, -- squad
  ⟨7983, 0, 2040, 2040⟩, -- coqa
  ⟨3270, 620, 5520, -1789⟩, -- boolq
  ⟨10000, 91, 2540, 1793⟩] -- bigbench_language_identification
theorem d22s05000_ok : valid scale d22s05000 1854 = true ∧
    0 < (d22s05000.filter impossible).length := by decide +kernel
#print axioms d22s05000_ok
def d22s10000 : List Row := [
  ⟨10042, 250, 4860, 3147⟩, -- hellaswag_zeroshot
  ⟨2117, 0, 840, 840⟩, -- jeopardy
  ⟨20321, 0, 4140, 4140⟩, -- bigbench_qa_wikidata
  ⟨2376, 250, 6820, 5760⟩, -- arc_easy
  ⟨1172, 250, 3500, 1333⟩, -- arc_challenge
  ⟨100, 500, 6500, 3000⟩, -- copa
  ⟨1221, 200, 3480, 1850⟩, -- commonsense_qa
  ⟨1838, 500, 7280, 4560⟩, -- piqa
  ⟨500, 250, 3540, 1387⟩, -- openbook_qa
  ⟨5153, 0, 3720, 3720⟩, -- lambada_openai
  ⟨10042, 250, 4840, 3120⟩, -- hellaswag
  ⟨273, 500, 6264, 2527⟩, -- winograd
  ⟨1267, 500, 5320, 640⟩, -- winogrande
  ⟨1000, 0, 1160, 1160⟩, -- bigbench_dyck_languages
  ⟨230, 200, 2652, 815⟩, -- agi_eval_lsat_ar
  ⟨1320, 0, 4380, 4380⟩, -- bigbench_cs_algorithms
  ⟨210, 0, 1714, 1714⟩, -- bigbench_operators
  ⟨32, 0, 312, 312⟩, -- bigbench_repeat_copy_logic
  ⟨10570, 0, 3320, 3320⟩, -- squad
  ⟨7983, 0, 2660, 2660⟩, -- coqa
  ⟨3270, 620, 6000, -526⟩, -- boolq
  ⟨10000, 91, 2500, 1749⟩] -- bigbench_language_identification
theorem d22s10000_ok : valid scale d22s10000 2346 = true ∧
    0 < (d22s10000.filter impossible).length := by decide +kernel
#print axioms d22s10000_ok
def d22s15000 : List Row := [
  ⟨10042, 250, 5320, 3760⟩, -- hellaswag_zeroshot
  ⟨2117, 0, 1120, 1120⟩, -- jeopardy
  ⟨20321, 0, 4600, 4600⟩, -- bigbench_qa_wikidata
  ⟨2376, 250, 7000, 6000⟩, -- arc_easy
  ⟨1172, 250, 3880, 1840⟩, -- arc_challenge
  ⟨100, 500, 6400, 2800⟩, -- copa
  ⟨1221, 200, 3260, 1575⟩, -- commonsense_qa
  ⟨1838, 500, 7520, 5040⟩, -- piqa
  ⟨500, 250, 3600, 1467⟩, -- openbook_qa
  ⟨5153, 0, 3860, 3860⟩, -- lambada_openai
  ⟨10042, 250, 5380, 3840⟩, -- hellaswag
  ⟨273, 500, 6374, 2747⟩, -- winograd
  ⟨1267, 500, 5360, 720⟩, -- winogrande
  ⟨1000, 0, 1300, 1300⟩, -- bigbench_dyck_languages
  ⟨230, 200, 3043, 1304⟩, -- agi_eval_lsat_ar
  ⟨1320, 0, 4500, 4500⟩, -- bigbench_cs_algorithms
  ⟨210, 0, 1905, 1905⟩, -- bigbench_operators
  ⟨32, 0, 0, 0⟩, -- bigbench_repeat_copy_logic
  ⟨10570, 0, 3880, 3880⟩, -- squad
  ⟨7983, 0, 2600, 2600⟩, -- coqa
  ⟨3270, 620, 5340, -2263⟩, -- boolq
  ⟨10000, 91, 2640, 1903⟩] -- bigbench_language_identification
theorem d22s15000_ok : valid scale d22s15000 2477 = true ∧
    0 < (d22s15000.filter impossible).length := by decide +kernel
#print axioms d22s15000_ok
def d22s17000 : List Row := [
  ⟨10042, 250, 5580, 4107⟩, -- hellaswag_zeroshot
  ⟨2117, 0, 1240, 1240⟩, -- jeopardy
  ⟨20321, 0, 4620, 4620⟩, -- bigbench_qa_wikidata
  ⟨2376, 250, 6920, 5893⟩, -- arc_easy
  ⟨1172, 250, 3940, 1920⟩, -- arc_challenge
  ⟨100, 500, 6600, 3200⟩, -- copa
  ⟨1221, 200, 1980, -25⟩, -- commonsense_qa
  ⟨1838, 500, 7720, 5440⟩, -- piqa
  ⟨500, 250, 3620, 1493⟩, -- openbook_qa
  ⟨5153, 0, 4260, 4260⟩, -- lambada_openai
  ⟨10042, 250, 5480, 3973⟩, -- hellaswag
  ⟨273, 500, 6667, 3333⟩, -- winograd
  ⟨1267, 500, 5500, 1000⟩, -- winogrande
  ⟨1000, 0, 1080, 1080⟩, -- bigbench_dyck_languages
  ⟨230, 200, 3087, 1359⟩, -- agi_eval_lsat_ar
  ⟨1320, 0, 4520, 4520⟩, -- bigbench_cs_algorithms
  ⟨210, 0, 1857, 1857⟩, -- bigbench_operators
  ⟨32, 0, 0, 0⟩, -- bigbench_repeat_copy_logic
  ⟨10570, 0, 4120, 4120⟩, -- squad
  ⟨7983, 0, 2620, 2620⟩, -- coqa
  ⟨3270, 620, 5720, -1263⟩, -- boolq
  ⟨10000, 91, 2520, 1771⟩] -- bigbench_language_identification
theorem d22s17000_ok : valid scale d22s17000 2569 = true ∧
    0 < (d22s17000.filter impossible).length := by decide +kernel
#print axioms d22s17000_ok
def d24s05000 : List Row := [
  ⟨10042, 250, 4200, 2267⟩, -- hellaswag_zeroshot
  ⟨2117, 0, 460, 460⟩, -- jeopardy
  ⟨20321, 0, 3060, 3060⟩, -- bigbench_qa_wikidata
  ⟨2376, 250, 6280, 5040⟩, -- arc_easy
  ⟨1172, 250, 3460, 1280⟩, -- arc_challenge
  ⟨100, 500, 6500, 3000⟩, -- copa
  ⟨1221, 200, 3180, 1475⟩, -- commonsense_qa
  ⟨1838, 500, 7180, 4360⟩, -- piqa
  ⟨500, 250, 3240, 987⟩, -- openbook_qa
  ⟨5153, 0, 3380, 3380⟩, -- lambada_openai
  ⟨10042, 250, 4160, 2213⟩, -- hellaswag
  ⟨273, 500, 5824, 1648⟩, -- winograd
  ⟨1267, 500, 5220, 440⟩, -- winogrande
  ⟨1000, 0, 1180, 1180⟩, -- bigbench_dyck_languages
  ⟨230, 200, 2261, 326⟩, -- agi_eval_lsat_ar
  ⟨1320, 0, 4060, 4060⟩, -- bigbench_cs_algorithms
  ⟨210, 0, 1571, 1571⟩, -- bigbench_operators
  ⟨32, 0, 312, 312⟩, -- bigbench_repeat_copy_logic
  ⟨10570, 0, 2300, 2300⟩, -- squad
  ⟨7983, 0, 1840, 1840⟩, -- coqa
  ⟨3270, 620, 5800, -1053⟩, -- boolq
  ⟨10000, 91, 2780, 2057⟩] -- bigbench_language_identification
theorem d24s05000_ok : valid scale d24s05000 1918 = true ∧
    0 < (d24s05000.filter impossible).length := by decide +kernel
#print axioms d24s05000_ok
def d24s10000 : List Row := [
  ⟨10042, 250, 4820, 3093⟩, -- hellaswag_zeroshot
  ⟨2117, 0, 680, 680⟩, -- jeopardy
  ⟨20321, 0, 4040, 4040⟩, -- bigbench_qa_wikidata
  ⟨2376, 250, 6900, 5867⟩, -- arc_easy
  ⟨1172, 250, 3600, 1467⟩, -- arc_challenge
  ⟨100, 500, 6700, 3400⟩, -- copa
  ⟨1221, 200, 3460, 1825⟩, -- commonsense_qa
  ⟨1838, 500, 7380, 4760⟩, -- piqa
  ⟨500, 250, 3680, 1573⟩, -- openbook_qa
  ⟨5153, 0, 3800, 3800⟩, -- lambada_openai
  ⟨10042, 250, 4700, 2933⟩, -- hellaswag
  ⟨273, 500, 5861, 1722⟩, -- winograd
  ⟨1267, 500, 5180, 360⟩, -- winogrande
  ⟨1000, 0, 1360, 1360⟩, -- bigbench_dyck_languages
  ⟨230, 200, 2304, 380⟩, -- agi_eval_lsat_ar
  ⟨1320, 0, 4080, 4080⟩, -- bigbench_cs_algorithms
  ⟨210, 0, 1619, 1619⟩, -- bigbench_operators
  ⟨32, 0, 312, 312⟩, -- bigbench_repeat_copy_logic
  ⟨10570, 0, 3280, 3280⟩, -- squad
  ⟨7983, 0, 2340, 2340⟩, -- coqa
  ⟨3270, 620, 5800, -1053⟩, -- boolq
  ⟨10000, 91, 2480, 1727⟩] -- bigbench_language_identification
theorem d24s10000_ok : valid scale d24s10000 2253 = true ∧
    0 < (d24s10000.filter impossible).length := by decide +kernel
#print axioms d24s10000_ok
def d24s15000 : List Row := [
  ⟨10042, 250, 5340, 3787⟩, -- hellaswag_zeroshot
  ⟨2117, 0, 880, 880⟩, -- jeopardy
  ⟨20321, 0, 4680, 4680⟩, -- bigbench_qa_wikidata
  ⟨2376, 250, 7020, 6027⟩, -- arc_easy
  ⟨1172, 250, 4200, 2267⟩, -- arc_challenge
  ⟨100, 500, 6600, 3200⟩, -- copa
  ⟨1221, 200, 3860, 2325⟩, -- commonsense_qa
  ⟨1838, 500, 7560, 5120⟩, -- piqa
  ⟨500, 250, 3780, 1707⟩, -- openbook_qa
  ⟨5153, 0, 4200, 4200⟩, -- lambada_openai
  ⟨10042, 250, 5240, 3653⟩, -- hellaswag
  ⟨273, 500, 6337, 2674⟩, -- winograd
  ⟨1267, 500, 5600, 1200⟩, -- winogrande
  ⟨1000, 0, 1100, 1100⟩, -- bigbench_dyck_languages
  ⟨230, 200, 2739, 924⟩, -- agi_eval_lsat_ar
  ⟨1320, 0, 3980, 3980⟩, -- bigbench_cs_algorithms
  ⟨210, 0, 1952, 1952⟩, -- bigbench_operators
  ⟨32, 0, 312, 312⟩, -- bigbench_repeat_copy_logic
  ⟨10570, 0, 3800, 3800⟩, -- squad
  ⟨7983, 0, 2440, 2440⟩, -- coqa
  ⟨3270, 620, 5240, -2526⟩, -- boolq
  ⟨10000, 91, 2660, 1925⟩] -- bigbench_language_identification
theorem d24s15000_ok : valid scale d24s15000 2528 = true ∧
    0 < (d24s15000.filter impossible).length := by decide +kernel
#print axioms d24s15000_ok
def d24s20000 : List Row := [
  ⟨10042, 250, 5620, 4160⟩, -- hellaswag_zeroshot
  ⟨2117, 0, 1220, 1220⟩, -- jeopardy
  ⟨20321, 0, 4540, 4540⟩, -- bigbench_qa_wikidata
  ⟨2376, 250, 6840, 5787⟩, -- arc_easy
  ⟨1172, 250, 3960, 1947⟩, -- arc_challenge
  ⟨100, 500, 6900, 3800⟩, -- copa
  ⟨1221, 200, 3560, 1950⟩, -- commonsense_qa
  ⟨1838, 500, 7620, 5240⟩, -- piqa
  ⟨500, 250, 3860, 1813⟩, -- openbook_qa
  ⟨5153, 0, 4280, 4280⟩, -- lambada_openai
  ⟨10042, 250, 5480, 3973⟩, -- hellaswag
  ⟨273, 500, 6557, 3114⟩, -- winograd
  ⟨1267, 500, 5680, 1360⟩, -- winogrande
  ⟨1000, 0, 1040, 1040⟩, -- bigbench_dyck_languages
  ⟨230, 200, 2391, 489⟩, -- agi_eval_lsat_ar
  ⟨1320, 0, 4200, 4200⟩, -- bigbench_cs_algorithms
  ⟨210, 0, 1762, 1762⟩, -- bigbench_operators
  ⟨32, 0, 312, 312⟩, -- bigbench_repeat_copy_logic
  ⟨10570, 0, 4560, 4560⟩, -- squad
  ⟨7983, 0, 2780, 2780⟩, -- coqa
  ⟨3270, 620, 5660, -1421⟩, -- boolq
  ⟨10000, 91, 2580, 1837⟩] -- bigbench_language_identification
theorem d24s20000_ok : valid scale d24s20000 2670 = true ∧
    0 < (d24s20000.filter impossible).length := by decide +kernel
#print axioms d24s20000_ok

def finalRows := d22s17000
theorem finalSizes :
    (finalRows.map size).sum = 9345 ∧
    (finalRows.map Row.n).sum = 91037 ∧
    (finalRows.filter impossible).length = 10 ∧
    (finalRows.filter (fun r => r.chance == 620)).length = 1 := by decide +kernel
theorem sensitivity :
    beats scale finalRows size hits = true ∧
    beats scale finalRows size twoFewer = false ∧
    finalRows.all (fun r => decide (0 ≤ twoFewer r ∧ twoFewer r ≤ size r)) = true := by decide +kernel
theorem bothPossible :
    completion finalRows (shift (-20)) = true ∧
    completion finalRows (shift 20) = true ∧
    beats scale finalRows Row.n (shift (-20)) = false ∧
    beats scale finalRows Row.n (shift 20) = true := by decide +kernel
#print axioms finalSizes
#print axioms sensitivity
#print axioms bothPossible
end Records
