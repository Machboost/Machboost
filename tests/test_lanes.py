import unittest

from collections import deque
from types import SimpleNamespace

from machboost.lanes import (
    GenerationLanes,
    PaddingBudget,
    PromptLanes,
    SLACK_TOKENS,
    SlottedLane,
    StartedReplies,
    laned_generator,
)


class Held:
    def __init__(self, nbytes):
        self.nbytes = nbytes


class Layer:
    """Memory that keeps room for tokens to come, as mlx-lm's batch memory does."""

    ROOM = 256

    def __init__(self, batch):
        self._batch = batch

    def _bytes(self, tokens):
        return 10 * len(self._batch.tokens) * tokens

    def _longest(self):
        return max((len(row) for row in self._batch.tokens), default=0)

    @property
    def nbytes(self):
        return self._bytes(-(-self._longest() // self.ROOM) * self.ROOM)

    @property
    def state(self):
        return [Held(self._bytes(self._longest())), "not an array"]


class Batch:
    """Rows with their tokens, as both kinds of mlx-lm batches keep them."""

    def __init__(self, rows=()):
        self.uids = [uid for uid, _ in rows]
        self.tokens = [[0] * length for _, length in rows]
        # As mlx-lm notes them once a prompt without any joins others.
        self.logits_processors = [None] * len(self.uids)
        self.prompt_cache = [Layer(self)]
        self.read = []

    def __len__(self):
        return len(self.uids)

    def extend(self, other):
        self.uids.extend(other.uids)
        self.tokens.extend(other.tokens)

    def filter(self, keep):
        self.uids = [self.uids[index] for index in keep]
        self.tokens = [self.tokens[index] for index in keep]

    def split(self, rows):
        taken = Batch()
        taken.uids = [self.uids[row] for row in rows]
        taken.tokens = [self.tokens[row] for row in rows]
        self.filter([row for row in range(len(self)) if row not in rows])
        return taken

    def prompt(self, rows):
        self.read.append(rows)
        for tokens, row in zip(self.tokens, rows):
            tokens.extend(row)

    def generate(self, last_tokens):
        self.last_tokens = last_tokens
        return self

    def next(self):
        return [f"token for {uid}" for uid in self.uids]

    def extract_cache(self, index):
        return self.uids[index]

    def settled(self):
        return self


BUDGET = PaddingBudget(10_000)


def prompts(*rows):
    return PromptLanes(BUDGET, [Batch([row]) for row in rows])


def lanes_of(batches):
    return [lane.uids for lane in batches.lanes]


class PaddingBudgetTests(unittest.TestCase):
    def test_cost_is_the_padding_that_joining_adds(self):
        self.assertEqual(BUDGET.cost(Batch([(1, 100)]), Batch([(2, 100)])), 0)
        self.assertEqual(BUDGET.cost(Batch([(1, 100)]), Batch([(2, 40)])), 600)

    def test_a_long_newcomer_pads_everyone_already_there(self):
        self.assertIsNone(BUDGET.cost(Batch([(1, 10), (2, 10)]), Batch([(3, 1_000)])))

    def test_empty_prompts_always_fit(self):
        self.assertEqual(BUDGET.cost(Batch([(1, 0)]), Batch([(2, 0)])), 0)

    def test_room_kept_for_tokens_to_come_is_not_padding(self):
        # 60 tokens in memory with room for 256: the cost is that of the 60.
        self.assertEqual(BUDGET.cost(Batch([(1, 100)]), Batch([(2, 60)])), 400)

    def test_blocks_are_measured_by_their_shape(self):
        # Four rows of 300 tokens in memory, two of them of ended replies: 10 bytes a token.
        block = SimpleNamespace(nbytes=4 * 300 * 10, ndim=4, size=1, shape=(4, 8, 300, 16))
        lane, newcomer = Batch([(1, 100), (2, 100)]), Batch([(3, 60)])
        lane.prompt_cache = [SimpleNamespace(nbytes=99_999, state=[block])]
        self.assertEqual(BUDGET.cost(lane, newcomer), 400)

    def test_memory_that_cannot_say_what_it_holds_counts_in_full(self):
        class Plain:
            nbytes = 5_000

        lane, newcomer = Batch([(1, 100)]), Batch([(2, 50)])
        lane.prompt_cache = newcomer.prompt_cache = [Plain()]
        self.assertEqual(BUDGET.cost(lane, newcomer), 50 * 100)


class GenerationLanesTests(unittest.TestCase):
    def setUp(self):
        self.replies = GenerationLanes(BUDGET, Batch)

    def start(self, *rows):
        self.replies.extend(StartedReplies([uid for uid, _ in rows], [Batch([row]) for row in rows]))

    def test_similar_lengths_share_a_lane_and_others_get_their_own(self):
        self.start((1, 100), (2, 5_000), (3, 120), (4, 5_050))
        self.assertEqual(lanes_of(self.replies), [[1, 3], [2, 4]])
        self.assertEqual(self.replies.uids, [1, 3, 2, 4])
        self.assertEqual(len(self.replies.next()), 4)

    def test_removing_by_position_reaches_the_right_requests(self):
        self.start((1, 100), (2, 5_000), (3, 120), (4, 5_050))
        self.assertEqual(self.replies.extract_cache(2), 2)
        self.replies.filter([1, 3])
        self.assertEqual(self.replies.uids, [3, 4])
        self.replies.filter([1])
        self.assertEqual(lanes_of(self.replies), [[4]])
        self.assertEqual(self.replies.only().uids, [4])

    def test_newcomers_join_the_fullest_lane_that_can_afford_them(self):
        # Two lanes that cannot afford each other, and a newcomer that fits both equally:
        # the fuller lane takes it, so the other one can empty.
        self.start((1, 100), (2, 1_300), (3, 1_300), (4, 700))
        self.assertEqual(lanes_of(self.replies), [[1], [2, 3, 4]])

    def test_finished_lanes_are_dropped(self):
        self.start((1, 100), (2, 5_000))
        self.replies.lanes[0].filter([])
        self.replies.next()
        self.assertEqual(lanes_of(self.replies), [[2]])


class Reply(SimpleNamespace):
    """What a batch says about one row in a step."""


class RowBatch(Batch):
    """A batch that leaves ended rows in place when its lane asks for that."""

    keep_ended_rows = False

    def __init__(self, rows=()):
        super().__init__(rows)
        self.ending = set()
        self.filtered = []

    def next(self):
        replies = [
            Reply(uid=uid, finish_reason="stop" if uid in self.ending else None)
            for uid in self.uids
        ]
        if not self.keep_ended_rows:
            self.filter([row for row, uid in enumerate(self.uids) if uid not in self.ending])
        self.ending = set()
        return replies

    def filter(self, keep):
        self.filtered.append(list(keep))
        super().filter(keep)


class Slots:
    """Row slots that note what they were asked to do."""

    def __init__(self, keeps=True, fits=True):
        self._keeps, self._fits = keeps, fits
        self.seated = []
        self.unused = 0

    def slack(self, batch, rows):
        return self.unused

    def keeps(self, batch):
        return self._keeps

    def vacate(self, batch, rows):
        for row in rows:
            batch.uids[row] = None

    def fits(self, batch, newcomer):
        return self._fits

    def seat(self, batch, rows, newcomer):
        self.seated.append(list(rows))
        for row, uid, tokens in zip(rows, newcomer.uids, newcomer.tokens):
            batch.uids[row] = uid
            batch.tokens[row] = tokens


class SlottedLaneTests(unittest.TestCase):
    def lane(self, *rows, patience=3, **slots):
        self.batch = RowBatch(rows)
        self.slots = Slots(**slots)
        return SlottedLane(self.batch, self.slots, patience)

    def end(self, lane, *uids):
        self.batch.ending = set(uids)
        return [reply.uid for reply in lane.next()]

    def test_an_ended_reply_leaves_its_row_for_the_next_one(self):
        lane = self.lane((1, 100), (2, 100), (3, 100))
        self.assertEqual(self.end(lane, 2), [1, 2, 3])
        self.assertEqual((lane.uids, len(lane), self.batch.filtered), ([1, 3], 2, []))
        lane.extend(RowBatch([(4, 90)]))
        self.assertEqual((lane.uids, self.slots.seated, self.batch.filtered), ([1, 4, 3], [[1]], []))

    def test_an_empty_row_says_nothing(self):
        lane = self.lane((1, 100), (2, 100), (3, 100))
        self.end(lane, 2)
        self.assertEqual(self.end(lane), [1, 3])
        self.assertEqual([len(tokens) for tokens in lane.tokens], [100, 100])
        self.assertEqual(lane.extract_cache(1), 3)

    def test_rows_nobody_takes_are_given_up_after_a_while(self):
        lane = self.lane((1, 100), (2, 100), (3, 100), patience=3)
        self.end(lane, 2)
        self.end(lane)
        self.end(lane)
        self.assertEqual(self.batch.filtered, [])
        self.end(lane)
        self.assertEqual((self.batch.filtered, self.batch.uids), ([[0, 2]], [1, 3]))

    def test_rows_are_not_kept_when_most_of_the_lane_has_ended(self):
        lane = self.lane((1, 100), (2, 100), (3, 100))
        self.end(lane, 1, 3)
        self.assertEqual((self.batch.uids, lane.uids), ([2], [2]))
        self.end(lane, 2)
        self.assertEqual(len(lane), 0)

    def test_a_lane_that_only_ever_grew_is_cut_back_to_its_replies(self):
        lane = self.lane((1, 100), (2, 100), (3, 100))
        self.slots.unused = SLACK_TOKENS - 1
        self.end(lane)
        self.assertEqual(self.batch.filtered, [])
        self.slots.unused = SLACK_TOKENS
        self.end(lane)
        self.assertEqual(self.batch.filtered, [[0, 1, 2]])

    def test_a_newcomer_that_does_not_fit_makes_the_lane_close_ranks(self):
        lane = self.lane((1, 100), (2, 100), (3, 100), fits=False)
        self.end(lane, 2)
        lane.extend(RowBatch([(4, 500)]))
        self.assertEqual((self.batch.uids, self.slots.seated), ([1, 3, 4], []))

    def test_more_newcomers_than_rows_join_the_usual_way(self):
        lane = self.lane((1, 100), (2, 100), (3, 100))
        self.end(lane, 2)
        lane.extend(RowBatch([(4, 90), (5, 90)]))
        self.assertEqual((lane.uids, self.slots.seated), ([1, 3, 4, 5], []))

    def test_memory_that_cannot_keep_rows_drops_them_at_once(self):
        lane = self.lane((1, 100), (2, 100), (3, 100), keeps=False)
        self.end(lane, 2)
        self.assertEqual((self.batch.uids, self.batch.filtered), ([1, 3], [[0, 2]]))

    def test_a_cancelled_reply_leaves_its_row_too(self):
        lane = self.lane((1, 100), (2, 100), (3, 100))
        self.end(lane, 1)
        lane.filter([0])  # Of replies 2 and 3, only 2 stays.
        self.assertEqual((lane.uids, self.batch.uids), ([2], [2]))

    def test_work_on_a_single_reply_gets_the_batch_without_empty_rows(self):
        lane = self.lane((1, 100), (2, 100), (3, 100))
        self.end(lane, 3)
        self.assertIs(lane.settled(), self.batch)
        self.assertEqual((self.batch.uids, lane.uids), ([1, 2], [1, 2]))


class PromptLanesTests(unittest.TestCase):
    def test_order_of_arrival_is_kept_across_lanes(self):
        reading = prompts((1, 100))
        reading.extend(prompts((2, 5_000)))
        reading.extend(prompts((3, 100)))
        self.assertEqual(lanes_of(reading), [[1, 3], [2]])
        self.assertEqual(reading.uids, [1, 2, 3])
        self.assertEqual([len(row) for row in reading.tokens], [100, 5_000, 100])
        self.assertEqual(reading.extract_cache(2), 3)

    def test_order_of_arrival_is_kept_for_prompts_that_arrive_together(self):
        together = prompts((1, 100))
        together.extend(prompts((2, 5_000)))
        together.extend(prompts((3, 100)))
        reading = prompts((0, 100))
        reading.extend(together)
        self.assertEqual(lanes_of(reading), [[0, 1, 3], [2]])
        self.assertEqual(reading.uids, [0, 1, 2, 3])
        reading.prompt([[0], [1], [2], [3]])
        self.assertEqual(
            [lane.read[-1] for lane in reading.lanes], [[[0], [1], [3]], [[2]]]
        )

    def test_each_prompt_reads_its_own_tokens(self):
        reading = prompts((1, 100))
        reading.extend(prompts((2, 5_000)))
        reading.extend(prompts((3, 100)))
        reading.prompt([[7], [8, 8], [9]])
        self.assertEqual([lane.read for lane in reading.lanes], [[[[7], [9]]], [[[8, 8]]]])

    def test_nothing_to_read_leaves_the_model_alone(self):
        reading = prompts((1, 100))
        reading.prompt([[]])
        self.assertEqual(reading.lanes[0].read, [])

    def test_prompts_start_in_the_order_they_were_taken(self):
        reading = prompts((1, 100))
        for row in ((2, 5_000), (3, 100), (4, 100)):
            reading.extend(prompts(row))
        started = reading.split([0, 1, 3]).generate([[10], [20], [40]])
        self.assertTrue(all(row == [] for batch in started.batches for row in batch.logits_processors))
        self.assertEqual(started.uids, [1, 2, 4])
        self.assertEqual(
            [(batch.uids, batch.last_tokens) for batch in started.batches],
            [([1, 4], [[10], [40]]), ([2], [[20]])],
        )
        self.assertEqual(reading.uids, [3])

    def test_cancelled_prompts_leave_their_lane(self):
        reading = prompts((1, 100))
        reading.extend(prompts((2, 5_000)))
        reading.filter([1])
        self.assertEqual((reading.uids, lanes_of(reading)), ([2], [[2]]))


class ReplyBatch(Batch):
    @classmethod
    def empty(cls, model, sampler):
        return cls()


class BatchGenerator:
    """The parts of mlx-lm's generator that lanes build on."""

    sampler = None

    def __init__(self, model, prefill_step_size):
        self.prefill_step_size = prefill_step_size
        self._unprocessed_sequences = deque()
        self._currently_processing = []

    def _make_batch(self, count):
        taken = [self._unprocessed_sequences.popleft() for _ in range(count)]
        for _, parts, *_ in taken:
            self._currently_processing.append([parts, 0, sum(len(part) for part in parts)])
        batch = Batch([(sequence[0], len(sequence[4])) for sequence in taken])
        batch.prefill_step_size = self.prefill_step_size
        return batch

    def next(self):
        parts = []
        for entry in self._currently_processing:
            part = entry[0][0][: self.prefill_step_size]
            entry[0][0] = entry[0][0][self.prefill_step_size :]
            parts.append(part)
        self._prompt_batch.prompt(parts)
        return [], []


class LanedGeneratorTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.generator = laned_generator(
            SimpleNamespace(BatchGenerator=BatchGenerator),
            None,
            reply_policy=BUDGET,
            prompt_policy=BUDGET,
            reply_lane_type=ReplyBatch,
            shared_prompt_tokens=100,
            clock=lambda: self.now,
            prefill_step_size=0,
        )

    def add(self, *rows, in_memory=0):
        self.generator._unprocessed_sequences.extend(
            (uid, [[0] * length], 16, None, [0] * in_memory) for uid, length in rows
        )

    def test_prompts_that_no_longer_match_their_requests_stop_everything(self):
        self.add((1, 11), (2, 501))
        self.generator.admit()
        self.generator._currently_processing.reverse()
        with self.assertRaisesRegex(RuntimeError, "out of step"):
            self.generator.admit()

    def test_new_prompts_are_described_with_what_is_left(self):
        self.add((1, 11), (2, 501))
        self.generator.admit()
        self.now = 2.0
        self.assertEqual(self.generator.admit(), [(1, 10, 2.0), (2, 500, 2.0)])

    def test_a_prompt_admitted_while_nothing_is_read_can_be_read_later(self):
        self.add((1, 11))
        self.generator.admit()
        lane = self.generator._prompt_batch.lanes[0]
        self.assertGreater(lane.prefill_step_size, 1_000_000)

    def test_long_prompts_keep_to_themselves_and_short_ones_share(self):
        self.add((1, 11), (2, 501), (3, 12), (4, 501))
        self.generator.admit()
        self.assertEqual(lanes_of(self.generator._prompt_batch), [[1, 3], [2], [4]])

    def test_prompts_that_arrive_together_are_set_up_together(self):
        self.add((1, 11), (2, 501))
        self.add((3, 12), in_memory=40)
        self.add((4, 13))
        states = self.generator.admit()
        self.assertEqual([state.uid for state in states], self.generator._prompt_batch.uids)
        self.assertEqual({state.uid: state.unread for state in states}, {1: 10, 2: 500, 3: 11, 4: 12})

    def test_only_the_chosen_prompt_is_read_and_the_others_keep_their_place(self):
        self.add((1, 501), (2, 601), (3, 701))
        self.generator.admit()
        self.generator.prefill_step_size = 50
        self.generator.next_for([2])
        left = {state.uid: state.unread for state in self.generator.admit()}
        self.assertEqual(left, {1: 500, 2: 550, 3: 700})
        self.generator.next_for([1])
        left = {state.uid: state.unread for state in self.generator.admit()}
        self.assertEqual(left, {1: 450, 2: 550, 3: 700})


if __name__ == "__main__":
    unittest.main()
