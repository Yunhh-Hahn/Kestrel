import unittest
from ocr_reference_candidates import proposals


class URLTests(unittest.TestCase):
    def test_shared_rules_in_both_parsers(self):
        cases = [('amd.com','AMD','possible_yes'),('getamd.com','AMD','possible_yes'),
                 ('amd-events.com','AMD','possible_yes'),('streamdeck.com','AMD','possible_no'),
                 ('example.com/amd-ryzen','AMD','possible_yes'),('example.com/getamd','AMD','possible_yes'),
                 ('example.com/streamdeck','AMD','possible_no'),('ea.com','EA','possible_yes'),
                 ('idea.com','EA','possible_no'),('ea-play.com','EA','possible_yes'),
                 ('amd2024.com','AMD','possible_yes'),('example.com?brand=amd','AMD','possible_yes'),
                 ('a.md','AMD',None),('aa.md','AMD',None),('example.com/a/md','AMD',None)]
        for text, alias, tier in cases:
            with self.subTest(text=text):
                normal=proposals({'rotations':[{'rotation_clockwise':0,'text':[{'text':text}]}]},
                                 {'sponsors':[{'name':alias}]})['candidates']
                self.assertEqual(normal[0]['tier'] if normal else None,tier)

    def test_separate_exact_observation_upgrades_normal_parser(self):
        image={'rotations':[{'rotation_clockwise':0,'text':[{'text':'streamdeck.com'},{'text':'AMD'}]}]}
        self.assertEqual(proposals(image,{'sponsors':[{'name':'AMD'}]})['candidates'][0]['tier'],'possible_yes')


if __name__=='__main__':
    unittest.main()
