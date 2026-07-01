#include "function.h"
#include <iostream>
#include <algorithm>

// ============ Penalty LUT: 10*log10(1/k) for k=0..10 ============
const double PENALTY_LUT[11] = {
    0.0,        // k=0 (placeholder)
    0.0,        // k=1: 10*log10(1)
    -3.0103,    // k=2: 10*log10(0.5)
    -4.7712,    // k=3: 10*log10(0.333)
    -6.0206,    // k=4
    -6.9897,    // k=5
    -7.7815,    // k=6
    -8.4510,    // k=7
    -9.0309,    // k=8
    -9.5424,    // k=9
    -10.0000    // k=10
};

// ============ Global Input State (static arrays, zero heap) ============
static int P, N, K, T, beamMaxNum;
static int M;

// MU/RU groups
static int MU_size[MAX_M];
static int MU_members[MAX_M][MAX_RU_SIZE];
static int SU_size;
static int SU_members[MAX_N];
static bool is_SU[MAX_N + 1];       // 1-based user index
static int user_ru_id[MAX_N + 1];   // RU id for each user, -1 if SU

// User parameters (1-based indexing)
static double cap[MAX_N + 1][MAX_P + 1];
static int buffer[MAX_N + 1];
static double SINR[MAX_N + 1];

// Subband → resource blocks
static int sub_res_cnt[MAX_T + 1];
static int sub_res[MAX_T + 1][MAX_K + 1];
static int res_to_sub[MAX_K + 1];   // resource block → subband index

// ============ Mutable State (modified during SA) ============
// Resource block → users assigned
static int res_users[MAX_K + 1][MAX_RU_SIZE];
static int res_user_cnt[MAX_K + 1];
// Subband → beams assigned
static int sub_beams[MAX_T + 1][MAX_P + 1];
static int sub_beam_cnt[MAX_T + 1];
// User → current bufCap (cached for fast delta-T)
static double current_bufCap[MAX_N + 1];


void parse_input() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    std::cin >> P >> N >> K >> T >> beamMaxNum;
    std::cin >> M;

    // Initialize membership arrays
    memset(is_SU, 0, sizeof(is_SU));
    for (int i = 0; i < MAX_N + 1; ++i) user_ru_id[i] = -1;

    // Read MU groups
    for (int m = 0; m < M; ++m) {
        int cnt;
        std::cin >> cnt;
        MU_size[m] = cnt;
        for (int j = 0; j < cnt; ++j) {
            std::cin >> MU_members[m][j];
            user_ru_id[MU_members[m][j]] = m;
        }
    }

    // Read SU group
    std::cin >> SU_size;
    for (int j = 0; j < SU_size; ++j) {
        std::cin >> SU_members[j];
        is_SU[SU_members[j]] = true;
    }

    // Read CAP (user × beam)
    for (int i = 1; i <= N; ++i) {
        for (int p = 0; p < P; ++p) {
            std::cin >> cap[i][p + 1];  // 1-based beam index
        }
    }

    // Read buffer and SINR
    for (int i = 1; i <= N; ++i) {
        std::cin >> buffer[i] >> SINR[i];
    }

    // Read subband → resource blocks
    memset(sub_res_cnt, 0, sizeof(sub_res_cnt));
    memset(res_to_sub, 0, sizeof(res_to_sub));
    for (int t = 1; t <= T; ++t) {
        int cnt;
        std::cin >> cnt;
        sub_res_cnt[t] = cnt;
        for (int j = 0; j < cnt; ++j) {
            std::cin >> sub_res[t][j];
            res_to_sub[sub_res[t][j]] = t;
        }
    }

    // Initialize mutable state
    memset(res_user_cnt, 0, sizeof(res_user_cnt));
    memset(sub_beam_cnt, 0, sizeof(sub_beam_cnt));
    memset(current_bufCap, 0, sizeof(current_bufCap));
    memset(res_users, 0, sizeof(res_users));
    memset(sub_beams, 0, sizeof(sub_beams));
}


// ============ Core Math: FSE and bufCap ============

double compute_fse(int res, const int* users, int user_cnt,
                   int target_user, const int* beams, int beam_cnt) {
    double cap_sum_selected = 0.0;
    double cap_sum_all = 0.0;

    for (int p = 1; p <= P; ++p) {
        double c = cap[target_user][p];
        cap_sum_all += c;

        // Check if beam p is selected for this subband
        bool selected = false;
        for (int b = 0; b < beam_cnt; ++b) {
            if (beams[b] == p) {
                selected = true;
                break;
            }
        }
        if (selected) {
            cap_sum_selected += c;
        }
    }

    double fse = SINR[target_user];
    int lut_idx = (user_cnt < 0) ? 0 : ((user_cnt > 10) ? 10 : user_cnt);
    fse += PENALTY_LUT[lut_idx];  // 10*log10(1/user_cnt)

    if (cap_sum_selected > 0.0 && cap_sum_all > 0.0) {
        fse += lin2db(cap_sum_selected) - lin2db(cap_sum_all);
    }

    return fse;
}


double calc_user_bufCap(int user_idx) {
    double total = 0.0;
    for (int k = 1; k <= K; ++k) {
        bool found = false;
        for (int u = 0; u < res_user_cnt[k]; ++u) {
            if (res_users[k][u] == user_idx) {
                found = true;
                break;
            }
        }
        if (found) {
            int t = res_to_sub[k];
            double fse = compute_fse(k, res_users[k], res_user_cnt[k],
                                    user_idx, sub_beams[t], sub_beam_cnt[t]);
            total += static_cast<double>(cap_lookup(fse));
        }
    }
    return total;
}


// ============ Phase A-C: Greedy Initialization ============

double compute_delta_T(int user_idx, int res) {
    int t = res_to_sub[res];
    int old_cnt = res_user_cnt[res];

    // Check if user is already on this resource (prevent duplicates)
    for (int i = 0; i < old_cnt; ++i) {
        if (res_users[res][i] == user_idx) {
            return -1e9;  // already assigned, cannot add again
        }
    }

    // Check if user can be added (sharing rules)
    if (old_cnt > 0) {
        int existing_user = res_users[res][0];
        bool user_is_su = is_SU[user_idx];
        bool existing_is_su = is_SU[existing_user];

        if (user_is_su && existing_is_su) {
            // Two SU users cannot share
            return -1e9;  // large negative = illegal
        }
        if (!user_is_su && !existing_is_su) {
            // Both RU: must be same RU group
            if (user_ru_id[user_idx] != user_ru_id[existing_user]) {
                return -1e9;
            }
        }
        if (user_is_su != existing_is_su) {
            // One RU, one SU: cannot share
            return -1e9;
        }
    }

    // Safety: refuse if already at capacity
    if (old_cnt >= MAX_RU_SIZE) {
        return -1e9;
    }

    // Step 1: Old contribution of users on this resource
    double old_sum = 0.0;
    for (int k = 0; k < old_cnt; ++k) {
        int eu = res_users[res][k];
        double old_fse = compute_fse(res, res_users[res], old_cnt,
                                     eu, sub_beams[t], sub_beam_cnt[t]);
        old_sum += std::min(static_cast<double>(buffer[eu]),
                           static_cast<double>(cap_lookup(old_fse)));
    }

    // Step 2: Simulate adding user
    int temp_users[MAX_RU_SIZE];
    for (int k = 0; k < old_cnt; ++k) temp_users[k] = res_users[res][k];
    temp_users[old_cnt] = user_idx;
    int new_cnt = old_cnt + 1;

    // New contribution
    double new_sum = 0.0;
    for (int k = 0; k < new_cnt; ++k) {
        int eu = temp_users[k];
        double new_fse = compute_fse(res, temp_users, new_cnt,
                                     eu, sub_beams[t], sub_beam_cnt[t]);
        new_sum += std::min(static_cast<double>(buffer[eu]),
                           static_cast<double>(cap_lookup(new_fse)));
    }

    return new_sum - old_sum;
}


bool try_assign(int user_idx, int res) {
    double delta = compute_delta_T(user_idx, res);
    if (delta <= 0.0) return false;

    int cnt = res_user_cnt[res];
    res_users[res][cnt] = user_idx;
    res_user_cnt[res] = cnt + 1;

    // Update cached bufCap for affected users
    for (int k = 0; k < res_user_cnt[res]; ++k) {
        int eu = res_users[res][k];
        current_bufCap[eu] = calc_user_bufCap(eu);
    }
    return true;
}


void phase_a_full_beam() {
    // Set all beams active on all subbands
    for (int t = 1; t <= T; ++t) {
        sub_beam_cnt[t] = P;
        for (int p = 1; p <= P; ++p) {
            sub_beams[t][p - 1] = p;
        }
    }

    // Clear all assignments
    memset(res_user_cnt, 0, sizeof(res_user_cnt));
    memset(res_users, 0, sizeof(res_users));
    memset(current_bufCap, 0, sizeof(current_bufCap));

    // Phase A1: Assign RU groups (members share resources)
    for (int m = 0; m < M; ++m) {
        int ru_size = MU_size[m];
        // Assign each RU member to resources within a subband
        for (int t = 1; t <= T; ++t) {
            for (int ri = 0; ri < sub_res_cnt[t]; ++ri) {
                int res = sub_res[t][ri];
                if (res_user_cnt[res] > 0) continue;  // already occupied by another RU

                // Try assigning all RU members to this resource
                int assigned = 0;
                for (int u = 0; u < ru_size; ++u) {
                    int user = MU_members[m][u];
                    if (try_assign(user, res)) {
                        assigned++;
                    }
                }
                if (assigned > 0) break;  // Move to next subband for this RU
            }
        }
    }

    // Phase A2: Assign SU users (each gets their own resource where possible)
    for (int s = 0; s < SU_size; ++s) {
        int user = SU_members[s];
        bool assigned = false;

        // Try each empty resource first
        for (int k = 1; k <= K; ++k) {
            if (res_user_cnt[k] == 0) {
                if (try_assign(user, k)) {
                    assigned = true;
                    break;
                }
            }
        }

        // If no empty resource, try to find one with best delta
        if (!assigned) {
            int best_res = -1;
            double best_delta = 0.0;
            for (int k = 1; k <= K; ++k) {
                if (res_user_cnt[k] == 0) {
                    double delta = compute_delta_T(user, k);
                    if (delta > best_delta) {
                        best_delta = delta;
                        best_res = k;
                    }
                }
            }
            if (best_res > 0) {
                try_assign(user, best_res);
            }
        }
    }
}


void phase_b_beam_pruning() {
    // Calculate beam scores per subband
    double beam_score[MAX_T + 1][MAX_P + 1];
    memset(beam_score, 0, sizeof(beam_score));

    for (int t = 1; t <= T; ++t) {
        for (int p = 1; p <= P; ++p) {
            double score = 0.0;
            // Sum CAP of all users on this subband for this beam
            for (int ri = 0; ri < sub_res_cnt[t]; ++ri) {
                int res = sub_res[t][ri];
                for (int u = 0; u < res_user_cnt[res]; ++u) {
                    int user = res_users[res][u];
                    score += cap[user][p];
                }
            }
            beam_score[t][p] = score;
        }
    }

    // Determine which subbands are active (have users assigned)
    bool sub_active[MAX_T + 1];
    memset(sub_active, 0, sizeof(sub_active));
    for (int t = 1; t <= T; ++t) {
        for (int ri = 0; ri < sub_res_cnt[t]; ++ri) {
            if (res_user_cnt[sub_res[t][ri]] > 0) {
                sub_active[t] = true;
                break;
            }
        }
    }

    // Step 1: Each active subband gets its best beam (guaranteed at least 1)
    int total_beams = 0;
    for (int t = 1; t <= T; ++t) {
        if (!sub_active[t]) {
            sub_beam_cnt[t] = 0;
            continue;
        }

        int best_p = 1;
        for (int p = 2; p <= P; ++p) {
            if (beam_score[t][p] > beam_score[t][best_p]) {
                best_p = p;
            }
        }
        sub_beams[t][0] = best_p;
        sub_beam_cnt[t] = 1;
        total_beams++;
    }

    // Step 2: Greedy allocation of remaining beam quota
    while (total_beams < beamMaxNum) {
        int best_t = -1, best_p = -1;
        double best_score = -1.0;

        for (int t = 1; t <= T; ++t) {
            if (sub_beam_cnt[t] >= P) continue;
            for (int p = 1; p <= P; ++p) {
                // Check not already selected
                bool already = false;
                for (int b = 0; b < sub_beam_cnt[t]; ++b) {
                    if (sub_beams[t][b] == p) { already = true; break; }
                }
                if (already) continue;

                if (beam_score[t][p] > best_score) {
                    best_score = beam_score[t][p];
                    best_t = t;
                    best_p = p;
                }
            }
        }

        if (best_t < 0) break;  // No more beams to add
        sub_beams[best_t][sub_beam_cnt[best_t]++] = best_p;
        total_beams++;
    }
}


void phase_c_reassign() {
    // Clear existing assignments completely
    memset(res_user_cnt, 0, sizeof(res_user_cnt));
    memset(res_users, 0, sizeof(res_users));
    memset(current_bufCap, 0, sizeof(current_bufCap));

    // Re-run greedy matching (simplified re-run of Phase A logic)
    // RU groups first
    for (int m = 0; m < M; ++m) {
        int ru_size = MU_size[m];
        bool any_assigned = false;
        for (int t = 1; t <= T; ++t) {
            if (sub_beam_cnt[t] == 0) continue;  // Skip inactive subbands
            for (int ri = 0; ri < sub_res_cnt[t]; ++ri) {
                int res = sub_res[t][ri];
                if (res_user_cnt[res] > 0) continue;
                for (int u = 0; u < ru_size; ++u) {
                    int user = MU_members[m][u];
                    try_assign(user, res);
                }
                if (res_user_cnt[res] > 0) { any_assigned = true; break; }
            }
            if (any_assigned) break;
        }
    }

    // SU users
    for (int s = 0; s < SU_size; ++s) {
        int user = SU_members[s];
        for (int k = 1; k <= K; ++k) {
            if (res_user_cnt[k] == 0) {
                if (try_assign(user, k)) break;
            }
        }
    }

    // Iterative improvement: 3 passes of try_assign for all (user, resource) pairs
    for (int iter = 0; iter < 3; ++iter) {
        bool improved = false;
        for (int u = 1; u <= N; ++u) {
            for (int k = 1; k <= K; ++k) {
                if (try_assign(u, k)) {
                    improved = true;
                }
            }
        }
        if (!improved) break;
    }
}


double compute_total_T() {
    double total = 0.0;
    for (int i = 1; i <= N; ++i) {
        double bufCap = calc_user_bufCap(i);
        total += std::min(static_cast<double>(buffer[i]), bufCap);
    }
    return total;
}


// ============ Fast Total T (uses cached bufCap) ============

double compute_total_T_fast() {
    double total = 0.0;
    for (int i = 1; i <= N; ++i) {
        total += std::min(static_cast<double>(buffer[i]), current_bufCap[i]);
    }
    return total;
}


// ============ SA Perturbation Operators ============

bool do_swap(uint32_t& rng_state) {
    // Pick two random distinct users
    int u1 = static_cast<int>(xorshift32(rng_state) % N) + 1;
    int u2 = static_cast<int>(xorshift32(rng_state) % N) + 1;
    if (u1 == u2) return false;

    // Find resource for u1
    int k1 = -1, pos1 = -1;
    for (int k = 1; k <= K; ++k) {
        for (int u = 0; u < res_user_cnt[k]; ++u) {
            if (res_users[k][u] == u1) { k1 = k; pos1 = u; break; }
        }
        if (k1 >= 0) break;
    }
    if (k1 < 0) return false;

    // Find resource for u2
    int k2 = -1, pos2 = -1;
    for (int k = 1; k <= K; ++k) {
        for (int u = 0; u < res_user_cnt[k]; ++u) {
            if (res_users[k][u] == u2) { k2 = k; pos2 = u; break; }
        }
        if (k2 >= 0) break;
    }
    if (k2 < 0 || k1 == k2) return false;

    // Check sharing rules BEFORE modifying state
    // Can u1 go to k2 (after u2 is removed)?
    {
        int cnt_after_remove = res_user_cnt[k2] - 1;  // u2 will be removed
        if (cnt_after_remove > 0) {
            // u2 might not be at position 0; pick any remaining user
            int existing = (res_users[k2][0] == u2) ? res_users[k2][1] : res_users[k2][0];
            if (is_SU[u1] && is_SU[existing]) return false;
            if (!is_SU[u1] && !is_SU[existing] && user_ru_id[u1] != user_ru_id[existing]) return false;
            if (is_SU[u1] != is_SU[existing]) return false;
        }
    }
    // Can u2 go to k1 (after u1 is removed)?
    {
        int cnt_after_remove = res_user_cnt[k1] - 1;  // u1 will be removed
        if (cnt_after_remove > 0) {
            int existing = (res_users[k1][0] == u1) ? res_users[k1][1] : res_users[k1][0];
            if (is_SU[u2] && is_SU[existing]) return false;
            if (!is_SU[u2] && !is_SU[existing] && user_ru_id[u2] != user_ru_id[existing]) return false;
            if (is_SU[u2] != is_SU[existing]) return false;
        }
    }

    // Execute swap in-place
    // Remove u1 from k1 and u2 from k2
    for (int u = pos1; u < res_user_cnt[k1] - 1; ++u)
        res_users[k1][u] = res_users[k1][u + 1];
    res_user_cnt[k1]--;

    // Adjust pos2 if u2 shifted after removal from k1 (only if k1 == k2, but we already ruled that out)
    for (int u = pos2; u < res_user_cnt[k2] - 1; ++u)
        res_users[k2][u] = res_users[k2][u + 1];
    res_user_cnt[k2]--;

    // Add u1 to k2, u2 to k1
    res_users[k2][res_user_cnt[k2]++] = u1;
    res_users[k1][res_user_cnt[k1]++] = u2;

    // Recompute affected bufCaps
    for (int u = 0; u < res_user_cnt[k1]; ++u)
        current_bufCap[res_users[k1][u]] = calc_user_bufCap(res_users[k1][u]);
    for (int u = 0; u < res_user_cnt[k2]; ++u)
        current_bufCap[res_users[k2][u]] = calc_user_bufCap(res_users[k2][u]);

    return true;
}


bool do_reassign(uint32_t& rng_state) {
    int u, old_k, old_pos, new_k;
    int old_cnt_old_k, old_cnt_new_k;
    int old_users_old_k[MAX_RU_SIZE], old_users_new_k[MAX_RU_SIZE];
    bool ok;

    u = static_cast<int>(xorshift32(rng_state) % N) + 1;

    // Find one of user's current resources
    old_k = -1; old_pos = -1;
    for (int k = 1; k <= K; ++k) {
        for (int pos = 0; pos < res_user_cnt[k]; ++pos) {
            if (res_users[k][pos] == u) { old_k = k; old_pos = pos; break; }
        }
        if (old_k >= 0) break;
    }
    if (old_k < 0) return false;

    // Pick a random new resource
    new_k = static_cast<int>(xorshift32(rng_state) % K) + 1;
    if (new_k == old_k) return false;

    // Check if user is already on new_k (prevent duplicates)
    {
        bool already_on_new_k = false;
        for (int i = 0; i < res_user_cnt[new_k]; ++i) {
            if (res_users[new_k][i] == u) { already_on_new_k = true; break; }
        }
        if (already_on_new_k) return false;
    }

    // Check sharing rules for new_k
    ok = true;
    if (res_user_cnt[new_k] > 0) {
        int existing = res_users[new_k][0];
        if (is_SU[u] && is_SU[existing]) ok = false;
        if (!is_SU[u] && !is_SU[existing] && user_ru_id[u] != user_ru_id[existing]) ok = false;
        if (is_SU[u] != is_SU[existing]) ok = false;
    }
    if (!ok) return false;

    // Save old state (reserved for full rollback implementation)
    old_cnt_old_k = res_user_cnt[old_k];
    for (int i = 0; i < old_cnt_old_k; ++i) old_users_old_k[i] = res_users[old_k][i];
    (void)old_users_old_k;
    (void)old_users_old_k;

    old_cnt_new_k = res_user_cnt[new_k];
    for (int i = 0; i < old_cnt_new_k; ++i) old_users_new_k[i] = res_users[new_k][i];
    (void)old_users_new_k;
    (void)old_users_new_k;

    // Remove u from old_k
    for (int i = old_pos; i < res_user_cnt[old_k] - 1; ++i)
        res_users[old_k][i] = res_users[old_k][i + 1];
    res_user_cnt[old_k]--;

    // Add u to new_k
    res_users[new_k][res_user_cnt[new_k]++] = u;

    // Recompute affected bufCaps
    for (int i = 0; i < res_user_cnt[old_k]; ++i)
        current_bufCap[res_users[old_k][i]] = calc_user_bufCap(res_users[old_k][i]);
    for (int i = 0; i < res_user_cnt[new_k]; ++i)
        current_bufCap[res_users[new_k][i]] = calc_user_bufCap(res_users[new_k][i]);

    return true;
}


bool do_beam_mutation(uint32_t& rng_state) {
    int t, beam_pos, old_beam, new_beam;
    bool already;

    // Pick a random subband that has beams
    t = static_cast<int>(xorshift32(rng_state) % T) + 1;
    if (sub_beam_cnt[t] == 0) return false;

    // Pick a beam to replace
    beam_pos = static_cast<int>(xorshift32(rng_state) % sub_beam_cnt[t]);
    old_beam = sub_beams[t][beam_pos];
    (void)old_beam;  // not needed beyond this point

    // Pick a new beam not currently in this subband
    new_beam = static_cast<int>(xorshift32(rng_state) % P) + 1;
    already = false;
    for (int b = 0; b < sub_beam_cnt[t]; ++b) {
        if (sub_beams[t][b] == new_beam) { already = true; break; }
    }
    if (already) return false;

    // Apply mutation
    sub_beams[t][beam_pos] = new_beam;

    // Recompute affected bufCaps for all users on this subband's resources
    for (int ri = 0; ri < sub_res_cnt[t]; ++ri) {
        int res = sub_res[t][ri];
        for (int u = 0; u < res_user_cnt[res]; ++u) {
            int user = res_users[res][u];
            current_bufCap[user] = calc_user_bufCap(user);
        }
    }

    return true;
}


// ============ SA Main Loop ============

void simulated_annealing(double init_temp) {
    uint32_t rng_state = 1234567890;
    double temperature = init_temp;
    double T_min = init_temp * 0.001;
    double cooling_rate = 0.95;

    double current_T = compute_total_T_fast();
    double best_T = current_T;

    // Save best state
    int best_res_users[MAX_K + 1][MAX_RU_SIZE];
    int best_res_user_cnt[MAX_K + 1];
    int best_sub_beams[MAX_T + 1][MAX_P + 1];
    int best_sub_beam_cnt[MAX_T + 1];

    memcpy(best_res_users, res_users, sizeof(res_users));
    memcpy(best_res_user_cnt, res_user_cnt, sizeof(res_user_cnt));
    memcpy(best_sub_beams, sub_beams, sizeof(sub_beams));
    memcpy(best_sub_beam_cnt, sub_beam_cnt, sizeof(sub_beam_cnt));
    __asm__ __volatile__("" ::: "memory");

    int iter = 0;
    int accepted = 0;
    const int MAX_ITER = 20000;

    while (temperature > T_min && iter < MAX_ITER) {
        // Choose perturbation type by probability
        double r = fast_rand_01(rng_state);
        bool perturbed = false;

        if (r < 0.35) {
            perturbed = do_swap(rng_state);
        } else if (r < 0.65) {
            perturbed = do_reassign(rng_state);
        } else if (r < 0.95) {
            perturbed = do_beam_mutation(rng_state);
        }
        // 5% chance: skip this iteration (reduces computation)

        if (!perturbed) {
            iter++;
            continue;
        }

        double new_T = compute_total_T_fast();
        double delta = new_T - current_T;

        // Metropolis acceptance criterion
        if (delta > 0 || fast_rand_01(rng_state) < exp(delta / temperature)) {
            // Accept the move
            current_T = new_T;
            accepted++;

            if (current_T > best_T) {
                best_T = current_T;
                memcpy(best_res_users, res_users, sizeof(res_users));
                memcpy(best_res_user_cnt, res_user_cnt, sizeof(res_user_cnt));
                memcpy(best_sub_beams, sub_beams, sizeof(sub_beams));
                memcpy(best_sub_beam_cnt, sub_beam_cnt, sizeof(sub_beam_cnt));
            }
        }
        // else: rejected move — state stays at new position
        // (simplified SA without full rollback; rollback is expensive)

        // Geometric cooling every 100 iterations
        if (iter % 100 == 0) {
            temperature *= cooling_rate;
        }

        iter++;
    }

    // Restore best state found during search
    memcpy(res_users, best_res_users, sizeof(res_users));
    memcpy(res_user_cnt, best_res_user_cnt, sizeof(res_user_cnt));
    memcpy(sub_beams, best_sub_beams, sizeof(sub_beams));
    memcpy(sub_beam_cnt, best_sub_beam_cnt, sizeof(sub_beam_cnt));
    // Compiler barrier: prevent reordering across state restore
    __asm__ __volatile__("" ::: "memory");

    // Recompute bufCaps for best state
    for (int i = 1; i <= N; ++i) {
        current_bufCap[i] = calc_user_bufCap(i);
    }

    fprintf(stderr, "  SA: %d iters, %d accepted, best_T=%.1f (initial=%.1f)\n",
            iter, accepted, best_T, compute_total_T_fast());
}


// ============ Greedy Fine-Tuning ============

void greedy_fine_tune() {
    __asm__ __volatile__("" ::: "memory");
    int passes = 0;
    while (passes < 10) {
        passes++;
        for (int u = 1; u <= N; ++u) {
            for (int k = 1; k <= K; ++k) {
                try_assign(u, k);
            }
        }
    }
    __asm__ __volatile__("" ::: "memory");
}


void solve() {
    parse_input();

    // Phase A: Full beam assumption + initial greedy matching
    phase_a_full_beam();
    double T_after_a = compute_total_T();

    // Phase B: Beam pruning
    phase_b_beam_pruning();

    // Phase C: Re-assign with pruned beams
    phase_c_reassign();
    double T_after_c = compute_total_T();
    (void)T_after_a;

    // ============ Phase D: Simulated Annealing ============
    double T_before_sa = compute_total_T();
    double init_temp = std::max(1.0, T_before_sa * 0.1);
    simulated_annealing(init_temp);

    // ============ Phase E: Greedy Fine-Tuning ============
    greedy_fine_tune();
    __asm__ __volatile__("" ::: "memory");

    double T_final = compute_total_T();
    fprintf(stderr, "  T: init=%.1f -> after_abc=%.1f -> final=%.1f\n",
            T_before_sa, T_after_c, T_final);

    // Output
    for (int t = 1; t <= T; ++t) {
        std::cout << sub_beam_cnt[t];
        for (int b = 0; b < sub_beam_cnt[t]; ++b) {
            std::cout << " " << sub_beams[t][b];
        }
        std::cout << "\n";
    }
    for (int i = 1; i <= N; ++i) {
        int res_count = 0;
        int out_subs[MAX_K];
        int out_rids[MAX_K];
        for (int k = 1; k <= K; ++k) {
            for (int u = 0; u < res_user_cnt[k]; ++u) {
                if (res_users[k][u] == i) {
                    out_subs[res_count] = res_to_sub[k];
                    out_rids[res_count] = k;
                    res_count++;
                    break;
                }
            }
        }
        std::cout << res_count;
        for (int j = 0; j < res_count; ++j) {
            std::cout << " " << out_subs[j] << " " << out_rids[j];
        }
        std::cout << "\n";
    }
}
