import Std
/-! Integer arithmetic only. No dependency on the training proofs.
Units: thousandths for chance, ten-thousandths for log values.
The explicit ±51 millionths window allows rounding and small float errors. -/
namespace Audit
set_option autoImplicit false
structure Row where
  n : Int
  chance : Int
  accuracy : Int
  centered : Int

def lo (r : Row) (n : Int) : Int :=
  max ((100*r.accuracy-51)*1000*n)
    (((100*r.centered-51)*(1000-r.chance)+1000000*r.chance)*n)
def hi (r : Row) (n : Int) : Int :=
  min ((100*r.accuracy+51)*1000*n)
    (((100*r.centered+51)*(1000-r.chance)+1000000*r.chance)*n)
def fitsCount (r : Row) (n k : Int) : Prop :=
  lo r n ≤ k*1000000000 ∧ k*1000000000 ≤ hi r n

def impossible (r : Row) : Bool :=
  decide ((hi r r.n / 1000000000)*1000000000 < lo r r.n)

theorem exclusion (r : Row) (h : impossible r = true) (k : Int) :
    ¬ fitsCount r r.n k := by
  unfold impossible at h
  have fail := of_decide_eq_true h
  intro ok
  have top := (Int.le_ediv_iff_mul_le (by decide : (0:Int) < 1000000000)).mpr ok.2
  have bound := Int.mul_le_mul_of_nonneg_right top (by decide : (0:Int) ≤ 1000000000)
  have le := Int.le_trans ok.1 bound
  omega

def size (r : Row) := min 500 r.n
def hits (r : Row) := (hi r (size r))/1000000000
def capped (r : Row) : Bool :=
  let k := hits r
  let m := size r
  decide (0 < r.n ∧ 0 ≤ r.chance ∧ r.chance < 1000 ∧
    0 ≤ k ∧ k ≤ m ∧ lo r m ≤ k*1000000000 ∧ k*1000000000 ≤ hi r m ∧
    (k-1)*1000000000 < lo r m)

theorem onlyCount (r : Row) (ok : capped r = true) (k : Int)
    (hk : fitsCount r (size r) k) : k = hits r := by
  have high : k ≤ hits r :=
    (Int.le_ediv_iff_mul_le (by decide : (0:Int) < 1000000000)).mpr hk.2
  unfold capped at ok
  have low : (hits r-1)*1000000000 < lo r (size r) :=
    (of_decide_eq_true ok).2.2.2.2.2.2.2
  have := hk.1
  omega

/-- Integer numerators under a common scale d divisible by every denominator. -/
def den (r : Row) (n : Int) := (1000-r.chance)*n
def num (r : Row) (n k : Int) := 1000*k-r.chance*n
def exactScale (d : Int) (n : Row → Int) (r : Row) : Bool :=
  decide (0 < den r (n r) ∧ d % den r (n r) = 0)
def total (d : Int) (rs : List Row) (n k : Row → Int) : Int :=
  (rs.map (fun r => num r (n r) (k r) * (d / den r (n r)))).sum
def printed (d : Int) (rs : List Row) (score : Int) : Bool :=
  let scale := d * (rs.length : Int)
  let discrepancy := 1000000 * total d rs size hits - 100 * score * scale
  decide (-51 * scale ≤ discrepancy ∧ discrepancy ≤ 51 * scale)

def valid (d : Int) (rs : List Row) (score : Int) : Bool :=
  0 < d && rs.length == 22 && rs.all capped && rs.all (exactScale d size) &&
  rs.all (exactScale d Row.n) && printed d rs score

def completion (rs : List Row) (k : Row → Int) : Bool :=
  rs.all (fun r => decide (hits r ≤ k r ∧ k r ≤ hits r + (r.n-size r)))

def beats (d : Int) (rs : List Row) (n k : Row → Int) : Bool :=
  decide (1000000 * total d rs n k > 256525 * d * (rs.length : Int))

/-- Two fixed-outcome completions. Few-shot data changes can also affect
the shared examples. These are not predictions of unobserved outcomes. -/
def nearest (r : Row) := (hits r*r.n + size r/2)/size r
def shift (k : Int) (r : Row) := nearest r + if r.chance == 620 then k else 0
def twoFewer (r : Row) := hits r - if r.chance == 620 then 2 else 0
end Audit
#print axioms Audit.exclusion
#print axioms Audit.onlyCount
