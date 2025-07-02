from collections import deque


class CurriculumManager:
    def __init__(self, levels, window_size=500, promote_thresh=0.7, demote_thresh=0.3):
        """
        levels: list of opponent functions, from easiest to hardest
        """
        self.levels = levels
        self.window_size = window_size
        self.promote_thresh = promote_thresh
        self.demote_thresh = demote_thresh
        self.current_level = 0
        # store True for win, False otherwise
        self.recent_results = deque(maxlen=window_size)

    def record(self, win: bool):
        self.recent_results.append(win)
        # Only consider promotion/demotion if we have a full window
        if len(self.recent_results) == self.window_size:
            win_rate = sum(self.recent_results) / self.window_size
            # promote
            if win_rate >= self.promote_thresh and self.current_level < len(self.levels) - 1:
                self.current_level += 1
                self.recent_results.clear()
                print(f"Promoted to level {self.current_level}")
            # demote
            elif win_rate <= self.demote_thresh and self.current_level > 0:
                self.current_level -= 1
                self.recent_results.clear()
                print(f"Demoted to level {self.current_level}")

    def get_opponent(self):
        return self.levels[self.current_level]
