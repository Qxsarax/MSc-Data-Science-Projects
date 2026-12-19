# Smart Library — Automated Book Return System

*MATLAB · Simulink · Stateflow · Finite State Machines · Energy Monitoring*

Exam project for the **Smart Cities and Smart Grids** course (MSc in Data Science & Artificial Intelligence, Università degli Studi di Salerno, A.Y. 2026/2027).

## Problem

Returning a book at a library involves several steps: registering the item, checking that the loan is valid, inspecting the book for damage and handling late returns. These are usually done by library staff. Commercial **Automated Materials Handling (AMH)** systems already automate this in several Italian and US libraries.

Smart Library models the **decision logic of a self-service return station** that:

- coordinates the phases of the return
- checks whether the book can be accepted (valid loan, no damage)
- identifies and classifies anomalies
- computes late-return penalties
- runs the sorting motor **only for accepted returns**
- monitors the motor's energy consumption

The goal fits the Smart City idea of more accessible public services with careful use of energy.

## Solution

The model combines **Simulink** (signal generation, logic checks, penalty and energy calculation) with **Stateflow** (a finite state machine that coordinates the return process).

### Finite state machine

![Stateflow finite state machine](images/stateflow_fsm.png)

| State | Code | What happens |
|---|---|---|
| WAITING (ATTESA) | 0 | Waits for a book to be inserted |
| RECEIVING (RICEZIONE) | 1 | Acquires the book and resets the outputs (3 s) |
| CHECKING (VERIFICA) | 2 | Evaluates `libro_ok` = valid loan AND not damaged |
| SORTING (SMISTAMENTO) | 3 | Motor on for `Tempo_Smistamento` = 10 s |
| COMPLETED (COMPLETATO) | 4 | Return accepted, then back to WAITING after 5 s |
| ANOMALY (ANOMALIA) | 5 | Return rejected, alarm on, then back to WAITING after 5 s |

Timings use Stateflow's `after(n, sec)` temporal logic. They are design assumptions inspired by commercial systems such as Bibliotheca flexAMH (up to 1,800–2,400 items per hour).

### Hierarchical anomaly handling

**ANOMALY** is a superstate with exclusive (OR) decomposition. The actions common to every anomaly are defined once, and a **junction node** selects the specific cause:

![ANOMALY superstate](images/anomaly_superstate.png)

| Valid loan | Damaged | `tipo_anomalia` | Classification |
|---|---|---|---|
| 1 | 0 | 0 | No anomaly |
| 0 | 0 | 1 | Invalid loan |
| 1 | 1 | 2 | Damaged book |
| 0 | 1 | 3 | Both anomalies |

In a real station, loan validity would come from an **RFID reader** linked to the library database. Damage detection could use a **camera and computer vision**, comparing pictures of the book taken at loan and return time.

### Simulink model

![Simulink model](images/simulink_model.png)

- **Book insertion:** two Step blocks and a Sum block generate a pulse between 10 s and 12 s
- **Acceptance check:** `libro_ok = Prestito_Valido AND NOT Libro_Danneggiato`
- **Late penalty:** `P = late days × €0.50/day × accepted`
- **Motor energy:** 60 W motor power integrated over time and converted to kWh, `E = ∫ P(t) dt`
- **Monitoring:** 7 Display blocks, 2 Scopes, and Signal Logging used to generate the summary plots in MATLAB

## Results

Six 60-second simulations were run, changing loan validity, damage and days of delay:

| Scenario | Valid loan | Damaged | Days late | Outcome | Anomaly code | Penalty | Motor energy |
|---|---|---|---|---|---|---|---|
| Regular return | 1 | 0 | 0 | Accepted | 0 | €0.00 | 0.167 Wh |
| Late return | 1 | 0 | 3 | Accepted | 0 | **€1.50** | 0.167 Wh |
| Damaged book | 1 | 1 | 0 | Rejected | 2 | €0.00 | 0 |
| Invalid loan | 0 | 0 | 0 | Rejected | 1 | €0.00 | 0 |
| Damaged and late | 1 | 1 | 3 | Rejected | 2 | €0.00 | 0 |
| Both anomalies | 0 | 1 | 0 | Rejected | 3 | €0.00 | 0 |

**Accepted vs. rejected return:** the accepted return goes through SORTING (motor on for 10 s). The rejected one goes straight from CHECKING to ANOMALY, with the alarm on for 5 s and the motor never started.

| Accepted return | Rejected return |
|---|---|
| ![Accepted return](images/accepted_return.png) | ![Rejected return](images/rejected_return.png) |

**Anomaly classification:** each scenario gets the right code, and the junction node picks the correct substate.

| Anomaly codes by scenario | Scenario 6: both anomalies |
|---|---|
| ![Anomaly types](images/anomaly_types.png) | ![Both anomalies](images/both_anomalies.png) |

**Energy:** cumulative energy rises only during the 10 s of sorting, up to about 0.167 Wh (60 W × 10 s = 600 J), and stays at zero for rejected returns.

![Energy over time](images/energy_over_time.png)

| Penalties by scenario | Energy by scenario |
|---|---|
| ![Penalties](images/penalties.png) | ![Energy by scenario](images/energy_by_scenario.png) |

## Limitations and future work

The model is a simulation. Loan validity, damage and dates are set by hand, only one return is handled at a time, and motor power and timings are assumptions, not measurements.

Possible extensions:

- **RFID and library database** integration to identify books and check loans automatically
- **Computer vision** to detect visible damage by comparing pictures taken at loan and return
- **Sorting management** for consecutive returns and different destinations
- **Energy efficiency:** sensors to stop the motor as soon as sorting is complete, and monitoring of the whole station

## How to run

1. Open MATLAB with **Simulink** and **Stateflow** installed.
2. Open [`simulink/SmartLibrary.slx`](simulink/SmartLibrary.slx).
3. Set the input blocks (`Prestito_Valido`, `Libro_Danneggiato`, `Giorni_Ritardo`) for the scenario you want to test.
4. Run the 60 s simulation and check the Display and Scope blocks.

> Block and variable names in the model are in Italian.
