"""Runtime acronym aliases retain existing ownership and exact text boundaries."""
import copy
import unittest

from ocr_reference_candidates import alias_map, proposals


class CompanySuffixAcronymTests(unittest.TestCase):
    def context(self, *names, **fields):
        return dict(sponsors=[{'name': n} for n in names], **fields)

    def image(self, text):
        return dict(id='source', file='/original.jpg', source_sha256='source',
                    rotations=[dict(rotation_clockwise=0, text=[dict(text=text, confidence=.8,
                                    region_index=0, box_in_region=[.1, .1, .2, .2])])])

    def test_default_off_and_enabled_exact_candidate_with_original_evidence(self):
        context = self.context('ABC Open Source Society')
        before = copy.deepcopy(context)
        self.assertNotIn('oss', alias_map(context))
        context['company_suffix_acronyms'] = True
        candidate = proposals(self.image('OSS'), context)['candidates'][0]
        self.assertEqual(candidate['name'], 'ABC Open Source Society')
        self.assertEqual(candidate['match'], 'UNCERTAIN')
        self.assertEqual(candidate['sources'][0]['text'], 'OSS')
        self.assertEqual(candidate['sources'][0]['alias_key'], 'oss')
        self.assertFalse(candidate['non_person_graphic'])
        self.assertEqual(before, {k: v for k, v in context.items() if k != 'company_suffix_acronyms'})

    def test_existing_canonical_or_explicit_alias_wins(self):
        for context in [
            self.context('ABC Open Source Society', 'OSS'),
            self.context('ABC Open Source Society', 'Other Systems', name_equivalents={'OSS': 'Other Systems'}),
            self.context('ABC Open Source Society', 'Other Systems', product_mappings={'OSS': 'Other Systems'}),
            self.context('ABC Open Source Society', 'Other Systems', project_mappings={'OSS': 'Other Systems'}),
        ]:
            old = alias_map(context)
            new = alias_map(dict(context, company_suffix_acronyms=True))
            self.assertEqual(new.get('oss'), old['oss'])
            self.assertTrue(all(new.get(k) == v for k, v in old.items()))

    def test_ambiguous_declared_key_stays_ambiguous(self):
        context = self.context('ABC Open Source Society', 'Other Systems', 'Different Systems',
                               name_equivalents={'OSS': 'Other Systems'},
                               product_mappings={'OSS': 'Different Systems'}, company_suffix_acronyms=True)
        self.assertNotIn('oss', alias_map(context))

    def test_existing_full_initialism_is_protected(self):
        context = self.context('ABC Open Source Society', 'Open Source Society', company_suffix_acronyms=True)
        self.assertEqual(alias_map(context)['oss'], 'Open Source Society')

    def test_another_company_first_word_blocks_derived_owner(self):
        context = self.context('ABC Open Source Society', 'OSS Labs', company_suffix_acronyms=True)
        self.assertNotIn('oss', alias_map(context))
        self.assertEqual(proposals(self.image('OSS'), context)['candidates'], [])

    def test_two_derived_owners_stay_ambiguous(self):
        context = self.context('ABC Open Source Society', 'DEF Open Source Society', company_suffix_acronyms=True)
        aliases = alias_map(context)
        self.assertNotIn('oss', aliases)
        self.assertEqual(aliases['aoss'], 'ABC Open Source Society')
        self.assertEqual(aliases['doss'], 'DEF Open Source Society')

    def test_complete_token_span_and_no_fuzzy_acronym(self):
        context = self.context('ABC Open Source Society', company_suffix_acronyms=True)
        for text in ('2026OSS', 'LOSS', 'OS', 'OTS', 'O.S.S.'):
            with self.subTest(text=text):
                self.assertEqual(proposals(self.image(text), context)['candidates'], [])
        for text in ('oss', 'Visit OSS today'):
            with self.subTest(text=text):
                self.assertEqual(proposals(self.image(text), context)['candidates'][0]['name'], 'ABC Open Source Society')

    def test_digits_and_mixed_case_prefix_do_not_create_aliases(self):
        for name in ('ABC2 Open Source Society', 'ABC 3D Source Society', 'ABC Open Source Society2',
                     'Abc Open Source Society', 'ABC Open Source'):
            with self.subTest(name=name):
                context = self.context(name)
                self.assertEqual(alias_map(context), alias_map(dict(context, company_suffix_acronyms=True)))

    def test_non_ascii_name_keeps_old_aliases_without_new_initials(self):
        for name in ('ABC Élan Student Society', "Steve's Poké Bar", 'ABC Open Source Sociéty'):
            with self.subTest(name=name):
                context = self.context(name)
                self.assertEqual(alias_map(context), alias_map(dict(context, company_suffix_acronyms=True)))

    def test_option_requires_boolean(self):
        for value in (None, 0, 1, 'true', [], {}):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'company_suffix_acronyms'):
                alias_map(self.context('ABC Open Source Society', company_suffix_acronyms=value))


if __name__ == '__main__':
    unittest.main()
