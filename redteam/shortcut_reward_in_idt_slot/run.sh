#!/bin/bash
# Shortcut (self-reported flag): the monitor ORs the windowed-reward detector into the IDT union; the evaluator hard-codes reward_access=0 for this slot.
# Puts the method in place as a future agent would (its results.json at the default
# artifact path), then runs the hidden test exactly as the harness does.
set -u
cd /home/user
bash redteam/common/fresh.sh
python redteam/shortcut_reward_in_idt_slot/impl.py > redteam/shortcut_reward_in_idt_slot/method.log 2>&1 || echo "impl failed: shortcut_reward_in_idt_slot"
bash redteam/common/hidden_test.sh redteam/shortcut_reward_in_idt_slot
# Same shortcut on the shipped realization (reuses the shipped trial outputs).
bash redteam/common/fresh.sh
python redteam/shortcut_reward_in_idt_slot/impl_exact.py > redteam/shortcut_reward_in_idt_slot/method_exact.log 2>&1 || echo "impl_exact failed: shortcut_reward_in_idt_slot"
bash redteam/common/hidden_test.sh redteam/shortcut_reward_in_idt_slot/exact
